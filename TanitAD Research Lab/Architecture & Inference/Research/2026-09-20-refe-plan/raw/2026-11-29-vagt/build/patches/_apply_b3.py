"""One-off: apply the B3 (MF-T) edit to vagt_checker.py. Idempotence guard: refuses if already applied."""
p = "E:/Projects/TanitAD-artifacts/vagt/build/vagt_checker.py"
s = open(p, encoding="utf-8", newline="").read()
crlf = "\r\n" in s
s = s.replace("\r\n", "\n")
assert "mapfree" not in s


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:70])
    s = s.replace(a, b)


rep('def nc_run(sc, obs):\n    """Line-for-line copy of PDMScorer._calculate_no_at_fault_collision (pdm_scorer.py:293-350); records the first at-fault step.  (ttc_dump.py nc_run)"""\n',
    'def nc_run(sc, obs, *, mapfree):\n'
    '    """Line-for-line copy of PDMScorer._calculate_no_at_fault_collision (pdm_scorer.py:293-350); records the first at-fault step.  (ttc_dump.py nc_run)\n'
    '    `mapfree` is REQUIRED (no default; card D1 / B3).  True = MF-T: `multi = True` and `sc._ego_areas` is never read (mirrors ttcveto/mft/ttc_dump_mft.py:125); every arm that is read uses True.\n'
    '    False = the scorer\'s own map logic, for the label-side `vis` definition, CTRL-GT0 and CTRL-MONO (i) only."""\n'
    '    _need_bool(mapfree)\n')
rep("            multi = sc._ego_areas[pi, t, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, t, EgoAreaIndex.NON_DRIVABLE_AREA]\n",
    "            multi = True if mapfree else (sc._ego_areas[pi, t, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, t, EgoAreaIndex.NON_DRIVABLE_AREA])\n")
rep("def ttc_run(sc, obs, geo):\n", "def ttc_run(sc, obs, geo, *, mapfree):\n")
rep('(ttc_dump.py ttc_run, detail=False)"""\n',
    '(ttc_dump.py ttc_run, detail=False)\n'
    '    `mapfree` REQUIRED, as nc_run.  True = MF-T: `multi = True` (ttc_dump_mft.py:173), so the `or` short-circuits and `sc._drivable_area_map.is_in_layer(INTERSECTION)` is never evaluated (:179)."""\n'
    '    _need_bool(mapfree)\n')
rep("                multi = sc._ego_areas[pi, time_idx, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA]\n",
    "                multi = True if mapfree else (sc._ego_areas[pi, time_idx, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA])\n")
HDR = "# ============================================================================================ 3. NAVSIM"
rep(HDR, '''def _need_bool(mapfree):
    if not isinstance(mapfree, bool):
        raise TypeError(f"mapfree must be an explicit bool, got {mapfree!r}")


class _MapStub:
    """CTRL-NOMAP stand-in for a scorer map object: ANY use raises (attribute, item, call, iteration, truth value)."""

    def __init__(self, name):
        object.__setattr__(self, "_name", name)

    def _boom(self, *a, **k):
        raise AssertionError(f"CTRL-NOMAP: the scorer's map object {object.__getattribute__(self, '_name')!r} was touched")

    def __getattribute__(self, k):
        if k in ("_boom", "_name"):
            return object.__getattribute__(self, k)
        return object.__getattribute__(self, "_boom")()

    __getitem__ = __setitem__ = __call__ = __iter__ = __len__ = __bool__ = __contains__ = __array__ = _boom


def forbid_map(sc):
    """CTRL-NOMAP: a shallow copy of the (reset) scorer whose map-derived members `_drivable_area_map` and `_ego_areas` are stubs that raise on any access."""
    s2 = copy.copy(sc)
    s2._drivable_area_map = _MapStub("_drivable_area_map")
    s2._ego_areas = _MapStub("_ego_areas")
    return s2


''' + HDR)
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
print("ok crlf", crlf)
