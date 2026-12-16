# Pinned SDK source-private headers

Every actual header is original upstream source from the commit in SOURCES.json,
verified before compiling. No header is a replacement implementation.
reflection.hpp also matches the already packaged public header byte for byte.
The relative upstream-layout symlink restores the SDK's source-tree include
spelling for dispatch.cpp without duplicating or changing that header.
These are isolated HOST build resources, not installed training dependencies.
