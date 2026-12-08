"""The drawn map: node positions grouped by course order, computed once by the pipeline so
every renderer draws the same picture and a layout can be checked in a test."""
from __future__ import annotations
from pydantic import BaseModel, Field


class LayoutNode(BaseModel):
    id: str                      # concept id
    x: float
    y: float
    group: int                   # unit (1-based video position); 0 = assumed before the course
    row: int                     # row inside the group, from 0
    col: int                     # column inside the row, from 0
    r: float                     # radius, from importance and dependents
    depth: int = 0               # longest prerequisite chain above it


class LayoutGroup(BaseModel):
    id: int                      # unit; 0 = assumed knowledge
    title: str
    video_id: str | None = None
    x: float                     # left edge of the box
    y: float                     # top edge of the box
    w: float
    h: float
    node_ids: list[str]
    collapsed: bool = False      # the renderer's default for this group


class LayoutView(BaseModel):
    """A subset of the map small enough to read: one per unit plus the whole course."""
    id: str                      # "all" or "unit-3"
    title: str
    node_ids: list[str]
    groups: list[int]


class Layout(BaseModel):
    nodes: list[LayoutNode]
    groups: list[LayoutGroup]
    views: list[LayoutView]
    width: float
    height: float
    params: dict = Field(default_factory=dict)
