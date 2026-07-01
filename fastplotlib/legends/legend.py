from functools import partial
from collections import OrderedDict
from typing import Iterable

import cmap as cmap_lib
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
from ..utils.functions import get_cmap_lut


# legend layout constants (world units)
LEGEND_FONT_SIZE = 6  # label text size
LEGEND_ROW_HEIGHT = 10  # vertical spacing between entries
LEGEND_LABEL_OFFSET = 10  # x-gap reserved for the glyph, before the label text
LEGEND_COLUMN_SPACING = 6  # extra x-gap between columns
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


def _get_cmap(graphic: Graphic) -> str | cmap_lib.Colormap | None:
    """
    Return the graphic's colormap (a name string or a ``cmap.Colormap``), else ``None``.

    Handles ``ImageVolumeGraphic``/``MeshGraphic`` (``.cmap`` is a name string or, for a
    custom colormap, a ``cmap.Colormap`` instance) and ``ScatterGraphic``/``LineGraphic``
    (``.cmap`` is a ``VertexCmap`` exposing a ``.name``). A ``cmap.Colormap`` is returned
    as-is so the swatch is built from the actual colormap rather than a name that may not
    be resolvable. Graphics without a usable cmap return ``None``.
    """
    try:
        cmap = getattr(graphic, "cmap", None)
    except Exception:
        cmap = None

    if isinstance(cmap, (str, cmap_lib.Colormap)):
        return cmap

    # VertexCmap (scatter/line) exposes a `.name` string (may be None if no cmap set)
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
        cmap = _get_cmap(self._graphic)
        if cmap is None:
            raise ValueError(
                f"Legend cannot resolve a colormap for graphic '{self._label}'."
            )

        # build a small quad textured with the colormap ramp (a mini-colorbar)
        colors = get_cmap_lut(cmap)  # (256, 4) RGBA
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
        max_rows: int = None,
        max_columns: int = None,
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

        max_rows: int, optional
            maximum entries per column before wrapping into a new column

        max_columns: int, optional
            maximum number of columns before wrapping into a new row of columns

        If both ``max_rows`` and ``max_columns`` are given and their product is
        less than the number of entries, a ``ValueError`` is raised. If only one is
        given the other is unbounded; if neither is given the column count is chosen
        automatically to best fill the dock (re-chosen when the dock is resized). The
        layout is (re)applied via :meth:`apply_layout`.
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
            # re-pick the column count and re-fill when the canvas/figure is resized
            self._plot_area.renderer.add_event_handler(self.apply_layout, "resize")
            # re-fit for the first few render cycles, once the real text bounds and
            # dock viewport are settled (pre-render estimates can be slightly off);
            # then stop so we don't fight manual zoom/pan
            self._refit_frames = 3
            figure = self._plot_area.get_figure()
            if figure is not None:
                figure.add_animations(self._post_render_fit, post_render=True)

        # TODO: refactor with "moveable graphic" base class once that's done
        self._mesh.add_event_handler(self._pointer_down, "pointer_down")
        self._plot_area.renderer.add_event_handler(self._pointer_move, "pointer_move")
        self._plot_area.renderer.add_event_handler(self._pointer_up, "pointer_up")

        self._last_position = None
        self._initial_controller_state = self._plot_area.controller.enabled

        self._max_rows = max_rows
        self._max_columns = max_columns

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

        # initial single-column placement; the final grid (max_rows / max_columns) is
        # applied by apply_layout() once the full set of entries is known
        x_pos = 0.0
        y_pos = -len(self._items) * LEGEND_ROW_HEIGHT

        # colormap-based graphics (volumes, or cmap-using mesh/scatter/line) get a
        # gradient swatch; otherwise dispatch by type to a solid-color glyph
        if _get_cmap(graphic) is not None:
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

    def _column_width(self) -> float:
        """Approximate world width of a single legend column (glyph + longest label)."""
        if not self._items:
            return 0.0
        max_chars = max(len(item.label) for item in self._items.values())
        return LEGEND_LABEL_OFFSET + max_chars * _WORLD_PER_CHAR

    def _legend_extent(self) -> tuple[float, float, float, float] | None:
        """
        World extent ``(left, right, top, bottom)`` of the legend.

        Prefers the *real* rendered bounding box (which reflects true laid-out text
        widths once the figure has drawn) and falls back to the pre-render estimate.
        """
        bbox = self._legend_items_group.get_world_bounding_box()
        if bbox is not None:
            left, bottom = float(bbox[0][0]), float(bbox[0][1])
            right, top = float(bbox[1][0]), float(bbox[1][1])
            if right > left and top > bottom:
                return left, right, top, bottom
        return self.get_extent()

    def _resolve_rows_per_column(self) -> int:
        """
        Resolve the number of rows per column from ``max_rows``/``max_columns``.

        Raises ``ValueError`` if both are set and their product is less than the
        number of entries (the grid cannot hold all labels).
        """
        n = len(self._items)
        if n == 0:
            return 1

        max_rows, max_columns = self._max_rows, self._max_columns

        if max_rows is not None and max_columns is not None:
            if max_rows * max_columns < n:
                raise ValueError(
                    f"max_rows ({max_rows}) x max_columns ({max_columns}) = "
                    f"{max_rows * max_columns} is less than the number of legend "
                    f"labels ({n})"
                )
            return max_rows

        if max_rows is not None:
            return max_rows

        if max_columns is not None:
            # distribute entries over at most max_columns columns
            return int(np.ceil(n / max_columns))

        # neither specified -> auto-choose the column count that best fills the dock
        return self._auto_rows_per_column(n)

    def _auto_rows_per_column(self, n: int) -> int:
        """
        Choose rows-per-column so the legend best fills its dock when fit to view.

        Picks the column count that maximizes the fit-all scale (and hence text size)
        for the dock's current width x height, so a single column is used until there
        are enough entries that extra columns enlarge the legend. Re-runs on resize,
        so widening the dock automatically adds columns. Falls back to a single column
        outside a laid-out Dock.
        """
        if self._plot_area.__class__.__name__ != "Dock":
            return n

        rect = self._plot_area.viewport.rect
        dock_w, dock_h = rect[2], rect[3]
        if dock_w <= 0 or dock_h <= 0:
            return n  # viewport not laid out yet; corrected by the post-render re-fit

        col_w = self._column_width() + LEGEND_COLUMN_SPACING
        best_cols, best_scale = 1, -1.0
        for cols in range(1, n + 1):
            rows = int(np.ceil(n / cols))
            content_w = cols * col_w
            content_h = rows * LEGEND_ROW_HEIGHT
            # fit-all scale = limiting of width/height fit (px per world)
            scale = min(dock_w / content_w, dock_h / content_h)
            if scale > best_scale:
                best_scale, best_cols = scale, cols

        return int(np.ceil(n / best_cols))

    def _relayout(self, rows_per_column: int):
        """Position all entries into a grid of ``rows_per_column`` rows per column."""
        rows_per_column = max(int(rows_per_column), 1)
        col_w = self._column_width() + LEGEND_COLUMN_SPACING

        for i, item in enumerate(self._items.values()):
            col, row = divmod(i, rows_per_column)
            x = col * col_w
            y = -row * LEGEND_ROW_HEIGHT
            item.world_object.world.x = x
            item._label_world_object.world.x = x + LEGEND_LABEL_OFFSET
            item.world_object.world.y = y
            item._position = (x, y)

        self._reset_mesh_dims()

    def apply_layout(self, *args):
        """
        Lay out the entries into columns per ``max_rows``/``max_columns`` (or the
        auto column count) and re-fit the dock. Raises ``ValueError`` if an explicit
        ``max_rows`` x ``max_columns`` grid is too small to hold all labels. ``*args``
        lets this double as a renderer "resize" handler.
        """
        if not self._items:
            return
        self._relayout(self._resolve_rows_per_column())
        self._fit_dock_camera()

    # px-per-world target so font_size renders at a legible on-screen size
    _LEGIBLE_SCALE = 2.8

    def recommended_dock_size(self, location: str) -> int:
        """
        Recommended dock size (px) so one column of the legend is legible.

        For left/right docks this is a width that fits one column; for top/bottom it
        is a height that fits the rows. The dock can always be resized afterwards via
        :attr:`dock_size` (which re-fills the legend).
        """
        if not self._items:
            return 100

        if location in ("left", "right"):
            return int(min(max(self._column_width() * self._LEGIBLE_SCALE, 120), 400))

        extent = self.get_extent()
        _, _, top, bottom = extent
        return int(min(max((top - bottom) * self._LEGIBLE_SCALE, 60), 400))

    @property
    def dock_size(self) -> int:
        """Get or set the size (px) of the dock holding the legend; setting re-fills it."""
        return self._plot_area.size

    @dock_size.setter
    def dock_size(self, value: int):
        self._plot_area.size = value
        # re-pick the auto column count for the new width, then re-fit
        self.apply_layout()

    def fit_to_dock(self):
        """Re-frame the legend to fill its dock at a legible scale (public alias)."""
        self._fit_dock_camera()

    def _fit_dock_camera(self, *args):
        """
        If this legend lives in a ``Dock``, frame its orthographic camera so the
        *entire* legend is visible and centered, filling the dock.

        The whole legend extent is shown (with a small margin); ``maintain_aspect``
        keeps text/markers undistorted, so the legend fills the dock in its limiting
        dimension. This guarantees the complete legend appears in figure exports
        without any manual zoom/pan. Use a larger dock (``dock_size``) or fewer rows
        per column (``max_columns``) to enlarge the text. ``*args`` lets this double
        as a renderer "resize" handler.
        """
        if self._plot_area.__class__.__name__ != "Dock" or not self._items:
            return

        left, right, top, bottom = self._legend_extent()
        cx, cy = (left + right) / 2, (top + bottom) / 2

        margin = 1.08  # a little breathing room around the content
        width = max(right - left, 1.0) * margin
        height = max(top - bottom, 1.0) * margin

        camera = self._plot_area.camera
        camera.maintain_aspect = True
        state = camera.get_state()
        state["width"] = width
        state["height"] = height
        state["position"] = (cx, cy, state["position"][2])
        camera.set_state(state)

    def _post_render_fit(self, *args):
        """
        Re-fit the dock camera for the first few render cycles, then unregister.

        Runs as a post-render figure animation so it uses the settled viewport rect
        and real (laid-out) text bounds, correcting the pre-render estimate. Stops
        after a few frames so it never overrides the user's manual zoom/pan.
        """
        self._fit_dock_camera()
        self._refit_frames -= 1
        if self._refit_frames <= 0:
            figure = self._plot_area.get_figure()
            try:
                figure.remove_animation(self._post_render_fit)
            except (KeyError, AttributeError):
                pass

    def remove_graphic(self, graphic: Graphic):
        self._graphics.remove(graphic)
        legend_item = self._items.pop(graphic._fpl_address)
        self._legend_items_group.remove(legend_item.world_object)
        self._reset_item_positions()

    def _reset_item_positions(self):
        # re-apply the grid (max_rows / max_columns) after add/remove/reorder
        self.apply_layout()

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
