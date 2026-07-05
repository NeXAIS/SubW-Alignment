def patch_multiprocess_resource_tracker_del() -> None:
    try:
        from multiprocess import resource_tracker
    except Exception:
        return

    cls = getattr(resource_tracker, "ResourceTracker", None)
    if cls is None:
        return
    original = getattr(cls, "__del__", None)
    if original is None or getattr(original, "__name__", "") == "_tompa_safe_resource_tracker_del":
        return

    def _tompa_safe_resource_tracker_del(self):
        try:
            original(self)
        except AttributeError as exc:
            if "_recursion_count" not in str(exc):
                raise

    cls.__del__ = _tompa_safe_resource_tracker_del

