## Clean Development & No Backward-Compatibility Bloat

The project is actively in development (`develop/*`). Do **NOT** carry legacy code or backward-compatibility shims for older versions:

- Remove dead code, unused branches, deprecated fallbacks, and obsolete parameters/adapters immediately when replacing a design.
- Do **NOT** add compatibility wrappers, dual-mode flags, or fallback paths solely to preserve old versions or old config schemas.
- Keep every module, config schema, and interface clean, minimal, explicit, and easy to read (clean & clear over backward compatibility).
