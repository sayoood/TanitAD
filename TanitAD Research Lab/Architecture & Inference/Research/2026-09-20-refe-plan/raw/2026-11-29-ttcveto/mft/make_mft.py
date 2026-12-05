"""MM 2026-11-29 (~19:05Z), gate F2 (VAGT card OPEN_DECISIONS D1): the checker inside NAVSIM's NC / TTC logic reads the HD map
(EgoAreaIndex.MULTIPLE_LANES / NON_DRIVABLE_AREA and the INTERSECTION layer), and the PI ruled 2026-11-28: no HD map at inference.
MF-T sets every map-derived term to the constant True: NC counts every ACTIVE_LATERAL collision as at fault, TTC flags every agent that is not
behind the ego. Both can only ADD flags (never a miss), and no map is read. This writes ttc_dump_mft.py from ttc_dump.py:
  VARS = c (real map; CONTROL c == table), d0 (real map; CONTROL == the landed dump's d0), d0m, a0m (MF-T on the d0 / a0 agent sets).
Gate F2 rule, committed here BEFORE any F2 part exists: the deciding cells are nc_ttc|{agg32, pdac*p_ep}|d0m with gate F's bar
(CI-lo > 0 and point >= +0.8); outcome 2 STANDS iff some ranking qualifies on d0m; else the VAGT build stops at the map term (next arm:
the vision-predicted drivable area from VDAC-TRK for NON_DRIVABLE_AREA, MULTIPLE_LANES / INTERSECTION still True). The ranking used is the
qualifying ranking with the larger point (as gate F). a0m is reported, not deciding."""
import os
S = "E:/Projects/TanitAD-artifacts/ttcveto/ttc_dump.py"
D = "E:/Projects/TanitAD-artifacts/ttcveto/mft/ttc_dump_mft.py"
s = open(S, encoding="utf-8").read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:90])
    s = s.replace(a, b)


rep('VARS = ["c", "c2", "d", "a", "b", "d0", "a0"]', 'VARS = ["c", "d0", "d0m", "a0m"]')
rep("    def nc_run(sc, obs):", "    def nc_run(sc, obs, mapfree=False):")
rep("    def ttc_run(sc, obs, geo, detail=False):", "    def ttc_run(sc, obs, geo, detail=False, mapfree=False):")
rep("                multi = sc._ego_areas[pi, t, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, t, EgoAreaIndex.NON_DRIVABLE_AREA]",
    "                multi = True if mapfree else (sc._ego_areas[pi, t, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, t, EgoAreaIndex.NON_DRIVABLE_AREA])")
rep("                    multi = sc._ego_areas[pi, time_idx, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA]",
    "                    multi = True if mapfree else (sc._ego_areas[pi, time_idx, EgoAreaIndex.MULTIPLE_LANES] or sc._ego_areas[pi, time_idx, EgoAreaIndex.NON_DRIVABLE_AREA])")
rep("                nc_, ft_ = nc_run(scorer, obsv[v])", "                nc_, ft_ = nc_run(scorer, obsv[v], mapfree=v.endswith(\"m\"))")
rep("                ttc_, tf_, ev = ttc_run(scorer, obsv[v], geo, detail=(v == \"c\"))",
    "                ttc_, tf_, ev = ttc_run(scorer, obsv[v], geo, detail=(v == \"c\"), mapfree=v.endswith(\"m\"))")
rep('            ok_c2 = int(((res["c2"][0] == res["c"][0]) & (res["c2"][2] == res["c"][2])).sum())', "            ok_c2 = 64")
rep('            obsv["a0"] = mk_obs(ob, [{k: p for k, p in polys[tt].items() if k in t0real} for tt in range(NM)], uq)\n',
    '            obsv["a0"] = mk_obs(ob, [{k: p for k, p in polys[tt].items() if k in t0real} for tt in range(NM)], uq)\n'
    '            obsv["d0m"] = obsv["d0"]; obsv["a0m"] = obsv["a0"]\n')
assert "mapfree" in s and s.count("ttc_run(sc, obs, geo, detail=False, mapfree=False)") == 1
compile(s, D, "exec")
open(D, "w", encoding="utf-8", newline="").write(s)
print("wrote", D)
