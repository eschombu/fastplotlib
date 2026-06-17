from datetime import datetime
from math import radians
from pathlib import Path

from imgui_bundle import imgui, icons_fontawesome_6 as fa, imgui_ctx
# Font Awesome icon reference: https://fontawesome.com/v6/search?ic=free-collection

from ..layouts._subplot import Subplot
from ._base import Figure, Window
from ..layouts._utils import IMGUI_TOOLBAR_HEIGHT
from ..utils import config

# angle (radians) each orbit-button press rotates the camera about the focal point
ORBIT_INCREMENT = radians(45)
DEFAULT_SAVE_PATH_PREFIX = 'snapshot'
TS_FORMAT = '%Y-%m-%d_%H-%M-%S'

try:
    # Display snapshot upon figure closure if matplotlib is installed
    import matplotlib.pyplot as mpl_plt  # (not a required dependency)
    import numpy as np
except ImportError:
    plt = None

class SubplotToolbar(Window):
    def __init__(self, subplot: Subplot):
        """
        Subplot toolbar shown below all subplots
        """
        super().__init__()

        self._subplot = subplot
        self._save_path_buf = ""  # persists across frames for the save dialog
        self._open_save_dialog = False  # deferred open_popup trigger (id-scope safe)

    def _orbit(self, d_azimuth: float, d_elevation: float):
        """Rotate the camera about the scene's focal point by the given angles (radians)."""
        controller = self._subplot.controller
        # all rotation controllers (orbit/trackball/fly) expose `rotate`; panzoom does not
        if hasattr(controller, "rotate"):
            controller.rotate(
                (d_azimuth, d_elevation), self._subplot.frame.rect, animate=False
            )

    def _save_snapshot(self, save_path: Path):
        figure = self._subplot
        while not isinstance(figure, Figure):
            figure = figure.parent
        if not isinstance(figure, Figure):
            print("Could not get fastplotlib Figure from input object", flush=True)
        elif mpl_plt is not None:
            snapshot = figure.export_numpy(rgb=True)
            figure_size = figure.canvas.get_physical_size()
            fig, ax = mpl_plt.subplots(figsize=tuple(np.asarray(figure_size) / 100))
            ax.imshow(snapshot)
            fig.savefig(save_path, bbox_inches="tight", dpi=300)
            mpl_plt.close(fig)
            print(f"Saved snapshot to {save_path}", flush=True)
        else:
            print("matplotlib is not installed, could not save snapshot!", flush=True)

    def update(self):
        # get subplot rect
        x, y, width, height = self._subplot.frame.rect

        # place the toolbar window below the subplot
        pos = (x + 1, y + height - IMGUI_TOOLBAR_HEIGHT)

        imgui.set_next_window_size((width - 18, 0))
        imgui.set_next_window_pos(pos)
        flags = (
            imgui.WindowFlags_.no_collapse
            | imgui.WindowFlags_.no_title_bar
            | imgui.WindowFlags_.no_background
        )

        imgui.begin(f"Toolbar-{hex(id(self._subplot))}", p_open=None, flags=flags)

        # push ID to prevent conflict between multiple figs with same UI
        snapshot_fig = None
        imgui.push_id(self._id_counter)
        with imgui_ctx.begin_horizontal(f"toolbar-{hex(id(self._subplot))}"):
            # autoscale button
            if imgui.button(fa.ICON_FA_MAXIMIZE):
                self._subplot.auto_scale()
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("autoscale scene")

            # center scene
            if imgui.button(fa.ICON_FA_ALIGN_CENTER):
                self._subplot.center_scene()
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("center scene")

            # checkbox controller
            _, self._subplot.controller.enabled = imgui.checkbox(
                fa.ICON_FA_COMPUTER_MOUSE, self._subplot.controller.enabled
            )
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("enable/disable controller")

            # checkbox maintain_aspect
            _, self._subplot.camera.maintain_aspect = imgui.checkbox(
                fa.ICON_FA_EXPAND, self._subplot.camera.maintain_aspect
            )
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("maintain aspect")

            # checkbox axes
            _, self._subplot.axes.visible = imgui.checkbox(
                fa.ICON_FA_CUBE, self._subplot.axes.visible
            )
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("enable/disable axes")

            # orbit buttons: rotate camera about the focal point in fixed increments
            # (3D/perspective views only -- not meaningful for orthographic/panzoom)
            if self._subplot.camera.fov != 0:
                if imgui.button(fa.ICON_FA_ARROW_LEFT):
                    self._orbit(ORBIT_INCREMENT, 0.0)
                if imgui.is_item_hovered(0):
                    imgui.set_tooltip("orbit left")

                if imgui.button(fa.ICON_FA_ARROW_RIGHT):
                    self._orbit(-ORBIT_INCREMENT, 0.0)
                if imgui.is_item_hovered(0):
                    imgui.set_tooltip("orbit right")

                if imgui.button(fa.ICON_FA_ARROW_UP):
                    self._orbit(0.0, ORBIT_INCREMENT)
                if imgui.is_item_hovered(0):
                    imgui.set_tooltip("orbit up")

                if imgui.button(fa.ICON_FA_ARROW_DOWN):
                    self._orbit(0.0, -ORBIT_INCREMENT)
                if imgui.is_item_hovered(0):
                    imgui.set_tooltip("orbit down")

            # save snapshot -> open dialog to specify path
            if imgui.button(fa.ICON_FA_CAMERA):
                # seed with a short, editable relative default (saved relative to cwd)
                prefix = config.last_save_path_prefix or DEFAULT_SAVE_PATH_PREFIX
                self._save_path_buf = f"{prefix}_{datetime.now().strftime(TS_FORMAT)}.png"
                # defer open_popup to outside the begin_horizontal id scope so it
                # matches begin_popup_modal's id (see below)
                self._open_save_dialog = True
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("save snapshot")

            # save viewpoint to global variable
            if imgui.button(fa.ICON_FA_MAGNIFYING_GLASS_LOCATION):
                config.global_view_state = {
                    'size': self._subplot.get_figure().canvas.get_logical_size(),
                    'state': self._subplot.camera.get_state(),
                }
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("save view")

            # move viewpoint based on manually stored global variable
            if imgui.button(fa.ICON_FA_LOCATION_CROSSHAIRS):
                if config.global_view_state is not None:
                    self._subplot.get_figure().canvas.set_logical_size(*config.global_view_state['size'])
                    self._subplot.camera.set_state(config.global_view_state['state'])
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("go to saved view")

            # move viewpoint based on automatically stored global variable
            if imgui.button(fa.ICON_FA_CLOCK_ROTATE_LEFT):
                if config.last_view_state is not None:
                    self._subplot.get_figure().canvas.set_logical_size(*config.last_view_state['size'])
                    self._subplot.camera.set_state(config.last_view_state['state'])
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("go to last view")

            # close figure and display snapshot
            if imgui.button(fa.ICON_FA_POWER_OFF):
                config.last_view_state = {
                    'size': self._subplot.get_figure().canvas.get_logical_size(),
                    'state': self._subplot.camera.get_state(),
                }
                figure = self._subplot
                while not isinstance(figure, Figure):
                    figure = figure.parent
                if not isinstance(figure, Figure):
                    print("Could not get fastplotlib Figure from input object", flush=True)
                else:
                    snapshot = figure.export_numpy(rgb=True)
                    figure_size = figure.canvas.get_physical_size()
                    figure.close()
                    if mpl_plt is not None:
                        snapshot_fig, ax = mpl_plt.subplots(figsize=tuple(np.asarray(figure_size) / 100))
                        ax.imshow(snapshot)
            if imgui.is_item_hovered(0):
                imgui.set_tooltip("close figure")

        # open the popup here, outside begin_horizontal's id scope, so its id
        # matches begin_popup_modal below
        if self._open_save_dialog:
            imgui.open_popup("Save snapshot")
            self._open_save_dialog = False

        # save-path dialog (must be issued every frame; shares this id scope)
        if imgui.begin_popup_modal(
            "Save snapshot", None, imgui.WindowFlags_.always_auto_resize
        )[0]:
            imgui.text("Save figure snapshot to:")
            imgui.set_next_item_width(400)
            _, self._save_path_buf = imgui.input_text("##save_path", self._save_path_buf)
            if imgui.button("Save"):
                save_path = Path(self._save_path_buf).expanduser()
                self._save_snapshot(save_path)
                last_save_path_no_ext = self._save_path_buf.rsplit('.', 1)[0]
                candidate_timestamp = '_'.join(last_save_path_no_ext.split('_')[-2:])
                try:
                    timestamp = datetime.strptime(candidate_timestamp, TS_FORMAT)
                    last_save_path_prefix = '_'.join(last_save_path_no_ext.split('_')[:2])
                except ValueError:
                    last_save_path_prefix = last_save_path_no_ext
                config.last_save_path_prefix = last_save_path_prefix
                imgui.close_current_popup()
            imgui.same_line()
            if imgui.button("Cancel"):
                imgui.close_current_popup()
            imgui.end_popup()

        # pop id when all UI has been written to window
        imgui.pop_id()

        # end window
        imgui.end()

        if snapshot_fig is not None and mpl_plt is not None:
            mpl_plt.show()
            mpl_plt.close(snapshot_fig)
