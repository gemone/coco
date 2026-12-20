"""Minimal host app used only to build the custom Flet desktop client.

The client embeds the coco editor Flutter extension so `uv run coco gui` can
use it in developer mode (`build/linux/<executable>` is picked up by
flet_desktop automatically).
"""

import flet as ft


def main(page: ft.Page) -> None:
    page.add(ft.Text("coco flet client"))


if __name__ == "__main__":
    ft.run(main)
