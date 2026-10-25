# coco

A coding agent framework named coco.

This distribution carries the core — configuration, discovery, profiles,
resolution, ownership accounting, and the event bus — plus the runtime host, an
inspection CLI, and the bundled profiles.

It ships no plugins. The core hosts an event loop and defines the interfaces; an
agent loop, a model provider, tools, and a UI are plugins, installed as separate
distributions. They register through the same `coco.plugins` entry point group as
a third-party one, so there is no code path only built-ins would traverse.
