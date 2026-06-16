from functools import partial
from collections import OrderedDict
from typing import Iterable

import numpy as np
import pygfx

from ..utils.enums import RenderQueue
from ..graphics import Graphic
from ..graphics.features import GraphicFeatureEvent, VertexColors
from ..graphics import (
    LineGraphic,
    ScatterGraphic,
    MeshGraphic,
    VectorsGraphic,
    LineCollection,
)
from ..utils import mesh_masks
from ..utils.functions import get_cmap


# legend layout constants (world units)
LEGEND_FONT_SIZE = 6  # label text size
LEGEND_ROW_HEIGHT = 10  # vertical spacing between entries
LEGEND_LABEL_OFFSET = 10  # x-gap reserved for the glyph, before the label text
# empirically, label text is ~0.5 * font_size wide per character; used to estimate
# the legend extent (and dock size) without needing a render to lay out the text
_WORLD_PER_CHAR = 0.5 * LEGEND_FONT_SIZE


def _get_uniform_color(graphic: Graphic) -> pygfx.Color | None:
    """
    Return a single ``pygfx.Color`` if the graphic has one uniform/single color.

    Returns ``None`` if the graphic has multiple distinct colors or no usable color
    attribute (e.g. a colormap-based graphic). Multi-color / colormap glyphs are a
    later increment; for now those graphics are skipped by the legend.
    """
    # a LineCollection's `.colors` is a CollectionFeature, not a single value; it is
    # "uniform" only if every member line resolves to the same single color
    if isinstance(graphic, LineCollection):
        member_colors = _collection_line_colors(graphic)
        if member_colors is None:
            return None
        unique = np.unique(member_colors, axis=0)
        if unique.shape[0] != 1:
            return None
        return pygfx.Color(unique[0])

    colors = getattr(graphic, "colors", None)
    if colors is None:
        return None

    # VertexColors feature -> (N, 4) array; only usable if all rows are identical
    if isinstance(colors, VertexColors):
        unique = np.unique(colors.value, axis=0)
        if unique.shape[0] != 1:
            return None
        return pygfx.Color(unique.ravel())

    # UniformColor path: `graphic.colors` is already a pygfx.Color / RGBA value
    try:
        return pygfx.Color(colors)
    except Exception:
        return None


def _get_cmap_name(graphic: Graphic) -> str | None:
    """
    Return the graphic's colormap name if it has one, else ``None``.

    Handles ``ImageVolumeGraphic``/``MeshGraphic`` (``.cmap`` is the name string) and
    ``ScatterGraphic``/``LineGraphic`` (``.cmap`` is a ``VertexCmap`` with a ``.name``).
    Non-string cmaps (e.g. a mesh given a Texture/dict) and graphics without a cmap
    return ``None``.
    """
    try:
        cmap = getattr(graphic, "cmap", None)
    except Exception:
        return None

    if cmap is None:
        return None
    if isinstance(cmap, str):
        return cmap

    # VertexCmap (scatter/line) exposes a `.name`
    name = getattr(cmap, "name", None)
    return name if isinstance(name, str) else None


def _collection_line_colors(graphic: LineCollection) -> np.ndarray | None:
    """
    Per-line representative colors of a ``LineCollection`` as an ``(N, 4)`` array.

    Returns ``None`` if any member line is itself multi-colored (and so has no single
    representative color), or the collection is empty.
    """
    cols = []
    for g in graphic.graphics:
        c = _get_uniform_color(g)
        if c is None:
            return None
        cols.append(list(c))

    if not cols:
        return None

    return np.asarray(cols, dtype=np.float32)


class LegendItem:
    def __init__(
        self,
        parent,
        graphic: Graphic,
        label: str,
        position: tuple[int, int],
    ):
        """
        Base class for a single legend entry: a type-specific glyph plus a text label.

        Subclasses implement ``_make_glyph()`` to build the marker WorldObject (a line,
        marker, mesh swatch, etc.). Everything else -- label text, grouping, positioning,
        color-change handling and click-to-highlight -- is shared here.

        Parameters
        ----------
        parent: Legend

        graphic: Graphic
            the graphic this entry represents

        label: str
            entry label; falls back to ``graphic.name`` if ``None``

        position: [x, y]
        """
        if label is None:
            if getattr(graphic, "name", None) is not None:
                label = graphic.name
            else:
                raise ValueError(
                    "Must specify `label` or Graphic must have a `name` to auto-use as the label"
                )

        self._parent = parent
        self._graphic = graphic
        self._label = label
        # single-color glyphs set this via `_solid_color()`; gradient (cmap) glyphs
        # leave it None and skip color-update / highlight behavior
        self._color = None
        self._position = position  # (x, y) layout position, kept for extent estimation

        # type-specific marker, built by the subclass (may set self._color)
        self._glyph_world_object = self._make_glyph()

        # follow color changes for single-color items with a per-vertex colors feature
        colors_feature = getattr(graphic, "colors", None)
        if self._color is not None and isinstance(colors_feature, VertexColors):
            colors_feature.add_event_handler(self._update_color)

        self._label_world_object = pygfx.Text(
            text=str(label),
            font_size=LEGEND_FONT_SIZE,
            screen_space=False,
            anchor="middle-left",
            material=pygfx.TextMaterial(
                alpha_mode="blend",
                aa=True,
                render_queue=RenderQueue.overlay,
                color="w",
                outline_color="w",
                outline_thickness=0,
                pick_write=True,
                depth_write=False,
                depth_test=False,
            ),
        )

        self.world_object = pygfx.Group()
        self.world_object.add(self._glyph_world_object, self._label_world_object)

        self.world_object.world.x = position[0]
        # offset the label to the right, leaving room for the glyph
        self._label_world_object.world.x = position[0] + LEGEND_LABEL_OFFSET

        self.world_object.world.y = position[1]

        self.world_object.add_event_handler(self._on_click, "click")

    def _make_glyph(self) -> pygfx.WorldObject:
        """Build and return the marker WorldObject for this entry. Implemented by subclasses."""
        raise NotImplementedError

    def _solid_color(self) -> pygfx.Color:
        """
        Resolve and store the graphic's single color, for solid-color glyphs.

        Raises ``ValueError`` if the graphic is not single-colored (it has multiple
        distinct colors and no colormap); such graphics are skipped by the legend.
        """
        color = _get_uniform_color(self._graphic)
        if color is None:
            raise ValueError(
                f"Legend cannot represent graphic '{self._label}': it has multiple "
                f"colors and no colormap. Use a colorbar for multi-colored graphics."
            )
        self._color = color
        return color

    @property
    def label(self) -> str:
        return self._label

    @label.setter
    def label(self, text: str):
        self._parent._check_label_unique(text)
        self._label_world_object.geometry.set_text(text)
        self._label = text

    def _update_color(self, ev: GraphicFeatureEvent):
        new_color = ev.info["value"]
        if np.unique(new_color, axis=0).shape[0] > 1:
            raise ValueError(
                "LegendError: graphic colors no longer appropriate for legend"
            )

        self._color = pygfx.Color(np.unique(new_color, axis=0).ravel())
        self._glyph_world_object.material.color = self._color

    def _on_click(self, ev):
        # left click -> toggle the graphic's visibility (works for every entry);
        # right click -> toggle the highlight color (only single-color entries)
        if ev.button == 1:
            self._graphic.visible = not self._graphic.visible
        elif ev.button == 2:
            self._toggle_highlight()

    def _toggle_highlight(self):
        # cmap swatches / vectors have no single color to swap
        if self._color is None:
            return

        graphic = self._graphic
        graphic_color = _get_uniform_color(graphic)

        if graphic_color is None:
            return

        if graphic_color == self._parent.highlight_color:
            graphic.colors = self._color
        else:
            # hacky but fine for now
            orig_color = pygfx.Color(self._color)
            graphic.colors = self._parent.highlight_color
            self._color = orig_color


class LineLegendItem(LegendItem):
    def _make_glyph(self) -> pygfx.WorldObject:
        # a short horizontal line stroke
        color = self._solid_color()
        data = np.array([[0, 0, 0], [3, 0, 0]], dtype=np.float32)
        return pygfx.Line(
            geometry=pygfx.Geometry(positions=data),
            material=pygfx.LineMaterial(
                alpha_mode="blend",
                render_queue=RenderQueue.overlay,
                thickness=8,
                color=color,
                pick_write=True,
                depth_write=False,
                depth_test=False,
            ),
        )


class LineCollectionLegendItem(LegendItem):
    """
    Legend entry for a LineCollection: a line stroke colored by the collection's
    per-line colors -- a solid stroke when the lines share a color, or a gradient
    stroke when they vary (e.g. a colormapped stack).
    """

    def _make_glyph(self) -> pygfx.WorldObject:
        colors = _collection_line_colors(self._graphic)

        if colors is None or len(colors) == 0:
            # members are individually multi-colored / unresolvable; fall back to a
            # single color (raises -> entry skipped if even that can't be resolved)
            color = self._solid_color()
            colors = np.array([list(color), list(color)], dtype=np.float32)
        elif len(colors) == 1:
            # a single line -> duplicate so the stroke has two vertices
            colors = np.repeat(colors, 2, axis=0)

        # a uniform collection behaves like a single-color entry (enables highlight)
        if np.unique(colors, axis=0).shape[0] == 1:
            self._color = pygfx.Color(colors[0])

        n = len(colors)
        xs = np.linspace(0, 3, n, dtype=np.float32)
        positions = np.column_stack(
            [xs, np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)]
        )
        return pygfx.Line(
            geometry=pygfx.Geometry(positions=positions, colors=colors),
            material=pygfx.LineMaterial(
                alpha_mode="blend",
                render_queue=RenderQueue.overlay,
                thickness=8,
                color_mode="vertex",
                pick_write=True,
                depth_write=False,
                depth_test=False,
            ),
        )


class ScatterLegendItem(LegendItem):
    def _make_glyph(self) -> pygfx.WorldObject:
        # a single filled marker matching the scatter's marker shape when it's a
        # uniform marker (pygfx accepts matplotlib-style chars like 'o','s','^');
        # fall back to a circle for per-point markers or unsupported shapes
        color = self._solid_color()
        # resolve a single marker shape: a uniform marker is a string; a per-vertex
        # marker (VertexMarkers) exposes a `.value` array -- use it if all the same
        marker = "circle"
        g_markers = getattr(self._graphic, "markers", None)
        if isinstance(g_markers, str):
            marker = g_markers
        elif g_markers is not None and hasattr(g_markers, "value"):
            shapes = np.unique(np.asarray(g_markers.value))
            if shapes.size == 1:
                marker = str(shapes[0])

        positions = np.array([[1.5, 0, 0]], dtype=np.float32)

        def _material(shape):
            return pygfx.PointsMarkerMaterial(
                color=color,
                size=12,
                marker=shape,
                edge_color=color,
                edge_width=0,
                alpha_mode="blend",
                render_queue=RenderQueue.overlay,
                pick_write=True,
                depth_write=False,
                depth_test=False,
            )

        try:
            material = _material(marker)
        except Exception:
            material = _material("circle")

        return pygfx.Points(geometry=pygfx.Geometry(positions=positions), material=material)


class MeshLegendItem(LegendItem):
    def _make_glyph(self) -> pygfx.WorldObject:
        # a small filled square swatch
        color = self._solid_color()
        glyph = pygfx.Mesh(
            pygfx.plane_geometry(5, 5),
            pygfx.MeshBasicMaterial(
                color=color,
                alpha_mode="blend",
                render_queue=RenderQueue.overlay,
                pick_write=True,
                depth_write=False,
                depth_test=False,
            ),
        )
        # center the swatch in the same x region the line/marker occupy
        glyph.world.x = 1.5
        return glyph


class SwatchLegendItem(LegendItem):
    """Legend entry for colormap-based graphics (e.g. volumes): a gradient swatch."""

    def _make_glyph(self) -> pygfx.WorldObject:
        name = _get_cmap_name(self._graphic)
        if name is None:
            raise ValueError(
                f"Legend cannot resolve a colormap name for graphic '{self._label}'."
            )

        # build a small quad textured with the colormap ramp (a mini-colorbar)
        colors = get_cmap(name)  # (256, 4) RGBA
        texture = pygfx.Texture(colors[np.newaxis, :, :], dim=2)
        glyph = pygfx.Mesh(
            pygfx.plane_geometry(6, 5),
            pygfx.MeshBasicMaterial(
                map=pygfx.TextureMap(texture, filter="linear"),
                alpha_mode="blend",
                render_queue=RenderQueue.overlay,
                pick_write=True,
                depth_write=False,
                depth_test=False,
            ),
        )
        # center the swatch in the same x region the line/marker occupy
        glyph.world.x = 1.5
        return glyph


class VectorsLegendItem(LegendItem):
    """Legend entry for a VectorsGraphic: a small arrow glyph."""

    def _make_glyph(self) -> pygfx.WorldObject:
        # VectorsGraphic bakes its color into the geometry rather than exposing a
        # colors feature, so read a representative (shaft) color, defaulting to white.
        # self._color is intentionally left None -> click toggles visibility (the
        # graphic has no settable colors to swap for a highlight).
        color = pygfx.Color("w")
        try:
            rgb = self._graphic.world_object.geometry.colors.data[0][:3]
            color = pygfx.Color(*rgb)
        except Exception:
            pass

        group = pygfx.Group()
        shaft = pygfx.Line(
            geometry=pygfx.Geometry(
                positions=np.array([[0, 0, 0], [2.6, 0, 0]], dtype=np.float32)
            ),
            material=pygfx.LineMaterial(
                alpha_mode="blend",
                render_queue=RenderQueue.overlay,
                thickness=6,
                color=color,
                pick_write=True,
                depth_write=False,
                depth_test=False,
            ),
        )
        head = pygfx.Mesh(
            pygfx.Geometry(
                positions=np.array(
                    [[2.4, 1.0, 0], [2.4, -1.0, 0], [4.0, 0, 0]], dtype=np.float32
                ),
                indices=np.array([[0, 1, 2]], dtype=np.int32),
            ),
            pygfx.MeshBasicMaterial(
                color=color,
                alpha_mode="blend",
                render_queue=RenderQueue.overlay,
                pick_write=True,
                depth_write=False,
                depth_test=False,
            ),
        )
        group.add(shaft, head)
        return group


class Legend(Graphic):
    def __init__(
        self,
        plot_area,
        highlight_color: str | tuple | np.ndarray = "w",
        max_rows: int = 5,
        *args,
        **kwargs,
    ):
        """

        Parameters
        ----------
        plot_area: Union[Plot, Subplot, Dock]
            plot area to put the legend in

        highlight_color: Union[str, tuple, np.ndarray], default "w"
            highlight color

        max_rows: int, default 5
            maximum number of rows allowed in the legend

        """
        self._graphics: list[Graphic] = list()

        # hex id of Graphic, i.e. graphic._fpl_address are the keys
        self._items: OrderedDict[str:LegendItem] = OrderedDict()

        super().__init__(*args, **kwargs)

        group = pygfx.Group()
        self._legend_items_group = pygfx.Group()
        self._set_world_object(group)

        self._mesh = pygfx.Mesh(
            pygfx.box_geometry(50, 10, 1),
            pygfx.MeshBasicMaterial(
                alpha_mode="blend",
                render_queue=RenderQueue.overlay,
                color=pygfx.Color([0.1, 0.1, 0.1, 1]),
                wireframe_thickness=10,
                depth_write=False,
                depth_test=False,
            ),
        )

        # Plane gets rendered before text and line
        self._mesh.render_order = -1

        self.world_object.add(self._mesh)
        self.world_object.add(self._legend_items_group)

        self.highlight_color = pygfx.Color(highlight_color)

        self._plot_area = plot_area
        self._plot_area.add_graphic(self)

        if self._plot_area.__class__.__name__ == "Dock":
            if self._plot_area.size < 1:
                self._plot_area.size = 100

        # TODO: refactor with "moveable graphic" base class once that's done
        self._mesh.add_event_handler(self._pointer_down, "pointer_down")
        self._plot_area.renderer.add_event_handler(self._pointer_move, "pointer_move")
        self._plot_area.renderer.add_event_handler(self._pointer_up, "pointer_up")

        self._last_position = None
        self._initial_controller_state = self._plot_area.controller.enabled

        self._max_rows = max_rows

        self._row_counter = 0
        self._col_counter = 0

    def graphics(self) -> tuple[Graphic, ...]:
        return tuple(self._graphics)

    def _check_label_unique(self, label):
        for legend_item in self._items.values():
            if legend_item.label == label:
                raise ValueError(
                    f"You have passed the label '{label}' which is already used for another legend item. "
                    f"All labels within a legend must be unique."
                )

    def add_graphic(self, graphic: Graphic, label: str = None):
        if graphic in self._graphics:
            raise KeyError(
                f"Graphic already exists in legend with label: '{self._items[graphic._fpl_address].label}'"
            )

        self._check_label_unique(label)

        new_col_ix = self._col_counter
        new_row_ix = self._row_counter

        x_pos = 0
        y_pos = 0

        if self._row_counter == self._max_rows:
            # set counters
            new_col_ix = self._col_counter + 1

            # get x position offset for this new column of LegendItems
            # start by getting the LegendItems in the previous column
            prev_column_items: list[LegendItem] = list(self._items.values())[
                -self._max_rows :
            ]
            # x position of LegendItems in previous column
            x_pos = prev_column_items[-1].world_object.world.x
            max_width = 0
            # get width of widest LegendItem in previous column to add to x_pos offset for this column
            for item in prev_column_items:
                bbox = item.world_object.get_world_bounding_box()
                width, height, depth = np.ptp(bbox, axis=0)
                max_width = max(max_width, width)

            # x position offset for this new column
            x_pos = x_pos + max_width + 15  # add 15 for spacing

            # rest row index for next iteration
            new_row_ix = 1
        else:
            if len(self._items) > 0:
                x_pos = list(self._items.values())[-1].world_object.world.x

            y_pos = new_row_ix * -LEGEND_ROW_HEIGHT
            new_row_ix = self._row_counter + 1

        # colormap-based graphics (volumes, or cmap-using mesh/scatter/line) get a
        # gradient swatch; otherwise dispatch by type to a solid-color glyph
        if _get_cmap_name(graphic) is not None:
            legend_item = SwatchLegendItem(self, graphic, label, position=(x_pos, y_pos))
        elif isinstance(graphic, LineCollection):
            legend_item = LineCollectionLegendItem(
                self, graphic, label, position=(x_pos, y_pos)
            )
        elif isinstance(graphic, LineGraphic):
            legend_item = LineLegendItem(self, graphic, label, position=(x_pos, y_pos))
        elif isinstance(graphic, ScatterGraphic):
            legend_item = ScatterLegendItem(self, graphic, label, position=(x_pos, y_pos))
        elif isinstance(graphic, MeshGraphic):
            legend_item = MeshLegendItem(self, graphic, label, position=(x_pos, y_pos))
        elif isinstance(graphic, VectorsGraphic):
            legend_item = VectorsLegendItem(self, graphic, label, position=(x_pos, y_pos))
        else:
            raise ValueError(
                f"Legend does not support graphics of type `{type(graphic).__name__}` yet."
            )

        self._legend_items_group.add(legend_item.world_object)
        self._reset_mesh_dims()

        self._graphics.append(graphic)
        self._items[graphic._fpl_address] = legend_item

        graphic.add_event_handler(partial(self.remove_graphic, graphic), "deleted")

        self._col_counter = new_col_ix
        self._row_counter = new_row_ix

        # reframe the dock camera so newly added labels are not clipped
        self._fit_dock_camera()

    def _reset_mesh_dims(self):
        bbox = self._legend_items_group.get_world_bounding_box()

        width, height, _ = np.ptp(bbox, axis=0)

        self._mesh.geometry.positions.data[mesh_masks.x_right] = width + 7
        self._mesh.geometry.positions.data[mesh_masks.x_left] = -5
        self._mesh.geometry.positions.data[mesh_masks.y_bottom] = 0
        self._mesh.geometry.positions.data[mesh_masks.y_bottom] = -height - 3
        self._mesh.geometry.positions.update_range()

    def get_extent(self) -> tuple[float, float, float, float] | None:
        """
        Estimate the world-space extent of the legend content as
        ``(left, right, top, bottom)``.

        Computed from item layout positions and label lengths so it is valid
        *before* a render (the text geometry bounds are only laid out on draw).
        Returns ``None`` if the legend is empty.
        """
        if not self._items:
            return None

        lefts, rights, tops, bottoms = [], [], [], []
        for item in self._items.values():
            x, y = item._position
            lefts.append(x)
            # label starts after the glyph offset; width ~ chars * per-char width
            rights.append(x + LEGEND_LABEL_OFFSET + len(item.label) * _WORLD_PER_CHAR)
            tops.append(y + LEGEND_ROW_HEIGHT / 2)
            bottoms.append(y - LEGEND_ROW_HEIGHT / 2)

        return min(lefts), max(rights), max(tops), min(bottoms)

    def recommended_dock_size(self, location: str) -> int:
        """
        Recommended dock size (px) so the legend's text is legible and not clipped.

        For left/right docks this is a width based on the longest label; for
        top/bottom docks it is a height based on the number of rows.
        """
        extent = self.get_extent()
        if extent is None:
            return 100

        left, right, top, bottom = extent
        # px-per-world target chosen so font_size renders at a legible on-screen size
        target = 2.3
        if location in ("left", "right"):
            return int(min(max((right - left) * target, 90), 320))
        return int(min(max((top - bottom) * target, 60), 320))

    def _fit_dock_camera(self):
        """
        If this legend lives in a ``Dock``, frame its orthographic camera to the
        legend content so labels are not clipped.

        Uses a square view sized to the larger content dimension with
        ``maintain_aspect=True``. This matches the framing that looked correct for
        short labels, but sized to the full content width so long labels fit;
        ``maintain_aspect`` keeps markers and text undistorted, and the (typically
        much taller) dock simply shows extra vertical margin.
        """
        if self._plot_area.__class__.__name__ != "Dock":
            return

        extent = self.get_extent()
        if extent is None:
            return

        left, right, top, bottom = extent
        cx, cy = (left + right) / 2, (top + bottom) / 2
        # square side = larger content dimension (+margin) so the full width fits
        side = max(right - left, top - bottom) * 1.1 + 4

        camera = self._plot_area.camera
        camera.maintain_aspect = True
        state = camera.get_state()
        state["width"] = side
        state["height"] = side
        state["position"] = (cx, cy, state["position"][2])
        camera.set_state(state)

    def remove_graphic(self, graphic: Graphic):
        self._graphics.remove(graphic)
        legend_item = self._items.pop(graphic._fpl_address)
        self._legend_items_group.remove(legend_item.world_object)
        self._reset_item_positions()

    def _reset_item_positions(self):
        for i, (graphic_loc, legend_item) in enumerate(self._items.items()):
            y_pos = i * -LEGEND_ROW_HEIGHT
            legend_item.world_object.world.y = y_pos
            legend_item._position = (legend_item._position[0], y_pos)

        self._reset_mesh_dims()
        self._fit_dock_camera()

    def reorder(self, labels: Iterable[str]):
        all_labels = [legend_item.label for legend_item in self._items.values()]

        if not set(labels) == set(all_labels):
            raise ValueError("Must pass all existing legend labels")

        new_items = OrderedDict()

        for label in labels:
            for graphic_loc, legend_item in self._items.items():
                if label == legend_item.label:
                    new_items[graphic_loc] = self._items.pop(graphic_loc)
                    break

        self._items = new_items
        self._reset_item_positions()

    def _pointer_down(self, ev):
        self._last_position = self._plot_area.map_screen_to_world(ev)
        self._initial_controller_state = self._plot_area.controller.enabled

    def _pointer_move(self, ev):
        if self._last_position is None:
            return

        self._plot_area.controller.enabled = False

        world_pos = self._plot_area.map_screen_to_world(ev)

        # outside viewport
        if world_pos is None:
            return

        delta = world_pos - self._last_position

        self.world_object.world.x = self.world_object.world.x + delta[0]
        self.world_object.world.y = self.world_object.world.y + delta[1]

        self._last_position = world_pos

        self._plot_area.controller.enabled = self._initial_controller_state

    def _pointer_up(self, ev):
        self._last_position = None
        if self._initial_controller_state is not None:
            self._plot_area.controller.enabled = self._initial_controller_state

    def __getitem__(self, graphic: Graphic) -> LegendItem:
        if not isinstance(graphic, Graphic):
            raise TypeError("Must index Legend with Graphics")

        if graphic._fpl_address not in self._items.keys():
            raise KeyError("Graphic not in legend")

        return self._items[graphic._fpl_address]
