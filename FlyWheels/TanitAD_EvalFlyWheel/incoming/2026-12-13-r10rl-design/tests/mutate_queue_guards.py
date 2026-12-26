"""Breaks each guard of thor_r10rl_stage0.sh (and of its env file) ONCE and requires the named tests to go RED.

Order: (1) the named tests of every mutation must be GREEN on the unmodified script (baseline); (2) each mutation is a counted text
replacement on a COPY (the real files are never touched); it must apply exactly `count` times; (3) pytest runs the named tests on the
copy through R10RLQ_SCRIPT / R10RLQ_ENV; the mutant is KILLED when pytest exits 1 (a test failed) and SURVIVED when it exits 0.
Exit 0 only if every mutant is killed. Result: tests/MUTATION_RESULTS.json.

    python -I tests/mutate_queue_guards.py [--jobs 4] [--only NAME]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
SCRIPT = KIT / "thor" / "thor_r10rl_stage0.sh"
ENVF = KIT / "thor" / "thor_r10rl_env.sh"
SCRATCH = Path(os.environ.get("R10RLQ_MUT_SCRATCH", "C:/Users/Admin/l6queue/mut"))

# (name, file, old, new, count, tests -k expression)
M = [
    ("scan_finds_itself", "s", ' [ "$pid" = "$BASHPID" ] && continue;', "", 2, "test_the_scan_does_not_find_itself"),
    ("hold_ignored", "s", "|| refuse hold", "|| echo hold", 1, "test_refuse_when_the_hold_file_exists or test_a_hold_file_written"),
    ("tree_sha_not_enforced", "s", "|| refuse tree_sha", "|| echo tree_sha", 1, "test_refuse_changed_or_unlisted_tree"),
    ("tree_sums_missing_ignored", "s", 'else refuse tree_sha "$TREE/TREE_SHA256SUMS missing" 11; fi', "else echo x; fi", 1, "test_refuse_tree_without_sums"),
    ("bridge_tree_not_set", "s", "export TANITAD_REPO=$TREE R8_LAUNCH_TREE=$TREE", "export X_REPO=$TREE R8_LAUNCH_TREE=$TREE", 1, "test_happy_path_argv"),
    ("battery_not_set", "s", " R8_BATTERY_CODE=$BATT                     #", "                     #", 1, "test_happy_path_argv"),
    ("scipy_overlay_first", "s", "PYTHONPATH=$TREE/stack:$TREE/taniteval:$R7CODE:$OVERLAY        #", "PYTHONPATH=$OVERLAY:$TREE/stack:$TREE/taniteval:$R7CODE        #", 1, "test_happy_path_argv"),
    ("workers_get_the_overlay", "s", "R10RL_LABEL_PP=$NV_PP:$TREE/taniteval     #", "R10RL_LABEL_PP=$NV_PP:$TREE/taniteval:$OVERLAY     #", 1, "test_happy_path_argv"),
    ("inherited_remap_leaks", "s", "unset REFCV6_KIT REFCV6_REMAP_OVERRIDES", "unset REFCV6_KIT", 1, "test_happy_path_argv"),
    ("run_config_instead_of_bridge_config", "e", "CFG=${R10RLQ_CFG:-$R/ckpt/config.json}", "CFG=${R10RLQ_CFG:-$NTD/runs/nt-a1x-cont-s0/config.json}", 1, "test_env_defaults_of_the_bridge"),
    ("go_file_not_required", "s", 'else refuse no_go "', 'else echo "', 1, "test_refuse_no_go_file or test_refuse_empty_go_file"),
    ("inputs_sha_not_enforced", "s", "[ $w = 0 ] || refuse inputs_sha", "[ $w = 0 ] || echo inputs_sha", 1, "test_refuse_inputs_sha_mismatch"),
    ("sums_file_missing_ignored", "s", 'else refuse inputs_sha "$IN/SHA256SUMS missing" 11; fi', "else echo sums_missing; fi", 1, "test_refuse_inputs_sums_missing"),
    ("commit_not_enforced", "s", '[ "$w" = "$COMMIT_PIN" ] || refuse commit', '[ "$w" = "$COMMIT_PIN" ] || echo commit', 1, "test_refuse_commit_mismatch or test_refuse_commit_file_missing"),
    ("ckpt_sha_not_enforced", "s", "|| refuse ckpt_sha", "|| echo ckpt_sha", 1, "test_refuse_checkpoint_sha"),
    ("config_sha_not_enforced", "s", "|| refuse config_sha", "|| echo config_sha", 1, "test_refuse_config_sha"),
    ("disk_not_enforced", "s", "|| refuse disk", "|| echo disk", 1, "test_refuse_low_disk"),
    ("disk_off_by_one", "s", '[ "$gb" -ge "$MIN_FREE_GB" ]', '[ "$gb" -gt "$MIN_FREE_GB" ]', 1, "test_disk_exactly_at_floor_is_enough"),
    ("missing_input_not_enforced", "s", 'refuse missing_input "$1" 10; fi', "echo x; fi", 1, "test_refuse_missing_input"),
    ("s3_never_detected", "s", 'echo "${hit# }"', 'echo ""', 1, "test_s3_running_or_armed_exits_with_a_marker or test_s3_manifest_in_runs_d_means_armed or test_s3_appearing"),
    ("s3_manifest_ignored", "s", '    hit="$hit env:$n"', '    : "$n"', 1, "test_s3_manifest_in_runs_d_means_armed"),
    ("finished_s3_still_blocks", "s", """grep -qE '"done": *true' "$RUNS/$n/summary.json" 2>/dev/null && continue""", "false && continue", 1, "test_finished_s3_run_does_not_block"),
    ("never_waits", "s", 'busy_now() { scan_all "$PAT_TRAINER $PAT_CHAINS $PAT_Q1 $PAT_Q2"; }', 'busy_now() { echo ""; }', 1, "test_waits_for_each_armed_process_then_goes or test_wait_names_the_pids or test_wait_times_out"),
    ("substring_match", "s", 'tok=${tok##*/}; for p in $pats; do [ "$tok" = "$p" ]', 'for p in $pats; do [[ "$tok" == *"$p"* ]]', 1, "test_substring_of_a_path"),
    ("queue2_not_watched", "e", 'PAT_Q2=${R10RLQ_PAT_Q2:-"thor_run_queue2.sh thor_xtac.sh thor_scrrw_dump.sh roll_scr.sh"}', 'PAT_Q2=${R10RLQ_PAT_Q2:-"nothing"}', 1, "test_waits_for_each_armed_process_then_goes"),
    ("chains_not_watched", "e", 'PAT_CHAINS=${R10RLQ_PAT_CHAINS:-"r10s3_wp10_chain.sh r10s3_hier_aux_chain.sh r10s3_e5_chain.sh"}', 'PAT_CHAINS=${R10RLQ_PAT_CHAINS:-"nothing"}', 1, "test_waits_for_each_armed_process_then_goes"),
    ("settle_pause_removed", "s", 'if [ "$settled" = 0 ] && [ "$SETTLE_S" != 0 ]; then settled=1; sleep "$SETTLE_S"; continue; fi', ":", 1, "test_idle_must_hold_after_the_settle_pause"),
    ("second_instance_allowed", "s", 'dup=$(scan_all "thor_r10rl_stage0.sh");', 'dup="";', 1, "test_refuse_second_instance"),
    ("lock_assertion_removed", "s", "; exit 15; fi", "; true; fi", 1, "test_lock_not_held_when_run_inside_without_the_outer"),
    ("gpu_query_not_retried", "s", '[ "$gtry" -lt "$GPU_TRIES" ] || break', "break", 1, "test_one_failed_gpu_query"),
    ("gpu_busy_not_checked", "s", '{ [ "$nsrc" = 0 ] && [ "${napps:-x}" = 0 ]; } ||', "true ||", 1, "test_gpu_busy_refuses_and_frees_the_lock"),
    ("nvidia_smi_rc_ignored", "s", '{ [ "$nsrc" = 0 ] && [', '{ true && [', 2, "test_nvidia_smi_failure_is_not_a_free_gpu"),
    ("busy_after_lock_ignored", "s", 'busy=$(busy_now); [ -z "$busy" ] ||', 'busy=""; [ -z "$busy" ] ||', 1, "test_busy_after_the_lock_never_waits"),
    ("s3_after_lock_ignored", "s", 's3=$(s3_state); [ -z "$s3" ] || { st "ZZR10RLQ_S3_PRIORITY $s3 (found after', 's3=""; [ -z "$s3" ] || { st "ZZR10RLQ_S3_PRIORITY $s3 (found after', 1, "test_s3_found_after_the_lock_exits"),
    ("lock_timeout_code_changed", "s", '"$FLOCK" -o -w "$LOCK_WAIT_S" -E 99', '"$FLOCK" -o -w "$LOCK_WAIT_S" -E 98', 1, "test_lock_held_by_another_job_times_out"),
    ("token_not_released", "s", "gpu_lock.release('$TOK')", "gpu_lock.check('$TOK')", 1, "test_bank_check_slow_stops_before_any_probe or test_every_exit_path_releases"),
    ("exit_trap_removed", "s", "trap on_exit EXIT", "trap : EXIT", 1, "test_bank_check_slow_stops_before_any_probe or test_every_exit_path_releases"),
    ("term_trap_removed", "s", "trap 'exit 143' TERM INT HUP", ":", 1, "test_resume_after_a_kill_signal"),
    ("child_not_killed_on_exit", "s", '  stop_child\n  if [ -n "$TOK" ]; then', '  if [ -n "$TOK" ]; then', 1, "test_resume_after_a_kill_signal"),
    ("bank_check_slow_ignored", "s", 'if awk -v v="$brate" -v m="$BANK_MAX"', 'if false && awk -v v="$brate" -v m="$BANK_MAX"', 1, "test_bank_check_slow_stops_before_any_probe"),
    ("bank_check_marker_not_needed", "s", '{ [ "$bn" = 200 ] && [ -n "$brate" ] && [ "$brig" = yes ]; } ||', "true ||", 1, "test_bank_check_without_a_good_marker_stops"),
    ("pace_guard_off", "s", """awk -v v="$PACE_V" -v m="$2" 'BEGIN{exit !(v+0 > m+0)}'""", "false", 1, "test_pace_guard_stops_run_a or test_pool_pace_guard"),
    ("pace_min_clips_ignored", "s", '[ "$PACE_N" -ge "$PACE_MIN_CLIPS" ] || return 1', ":", 1, "test_pace_guard_waits_for_100_clips"),
    ("pace_limit_sample_loosened", "e", "PACE_SAMPLE_MAX=${R10RLQ_PACE_SAMPLE_MAX:-1.5}", "PACE_SAMPLE_MAX=${R10RLQ_PACE_SAMPLE_MAX:-3.0}", 1, "test_pace_guard_stops_run_a or test_env_defaults"),
    ("pace_limit_pool_loosened", "e", "PACE_POOL_MAX=${R10RLQ_PACE_POOL_MAX:-0.4}", "PACE_POOL_MAX=${R10RLQ_PACE_POOL_MAX:-0.6}", 1, "test_pool_pace_guard or test_env_defaults"),
    ("c1_not_a_stop", "s", 'if [ "$CTRL_VERDICT" != PASS ]; then stop_now "C1_s$s"', 'if [ "$CTRL_VERDICT" = NEVER ]; then stop_now "C1_s$s"', 1, "test_c1_seed0_not_pass or test_c1_no_verdict or test_c1_with_no_marker or test_c1_seed1"),
    ("c3_becomes_a_stop", "s", "the queue goes on\"; fi", "the queue goes on\"; exit 41; fi", 1, "test_c3_not_pass_goes_on"),
    ("c1_csv_not_swapped", "s", 'else ARGS=(check-pick --dump "$OUT/sample_s1" --banked "$BANKED_S1" --banked-other-seed "$BANKED_S0"); fi',
     'else ARGS=(check-pick --dump "$OUT/sample_s1" --banked "$BANKED_S0" --banked-other-seed "$BANKED_S1"); fi', 1, "test_happy_path_argv"),
    ("reader_expect_hold_100", "s", '--expect-hold "$EXPECT_HOLD"', "--expect-hold 100", 1, "test_happy_path_argv"),
    ("pool_launches_out_of_order", "s", "for n in 5000 10000 20000; do\n  if ! is_done", "for n in 20000 10000 5000; do\n  if ! is_done", 1, "test_happy_path_argv"),
    ("success_judged_by_rc", "s", 'if [ -n "$why" ]; then\n    st "ZZR10RLQ_FAIL_$tag', 'why=""; if [ -n "$why" ]; then\n    st "ZZR10RLQ_FAIL_$tag', 1, "test_probe_without_done_line or test_parity_failure or test_resume_after_a_death"),
    ("done_count_not_compared", "s", '[ -n "$n_meta" ] && [ "$n_done" = "$n_meta" ] || why=', "true || why=", 1, "test_done_count_must_equal"),
    ("sample_count_not_checked", "s", '[ "$expn" = 0 ] || [ "$n_done" = "$expn" ] || why=', "true || why=", 1, "test_sample_with_the_wrong_token_count"),
    ("done_steps_run_again", "s", 'if ! is_done "B_$n"; then', "if true; then", 1, "test_resume_after_a_death"),
    ("done_marker_before_check", "s", '  mark_done "$tag"; st "ZZR10RLQ_${tag}_DONE', '  st "ZZR10RLQ_${tag}_DONE', 1, "test_rerun_after_done_launches_nothing_new"),
    ("gpu_cap_off", "s", "gpu_used() { echo $(( GPU_PREV + $(date +%s) - T_LOCK )); }", "gpu_used() { echo 0; }", 1, "test_gpu_time_cap"),
    ("gpu_cap_not_accumulated", "s", 'GPU_PREV=$(cat "$STATE/gpu_seconds" 2>/dev/null);', "GPU_PREV=0;", 1, "test_gpu_time_used_in_earlier_attempts_counts"),
    ("gpu_cap_default_changed", "e", "GPU_CAP_S=${R10RLQ_GPU_CAP_S:-10800}", "GPU_CAP_S=${R10RLQ_GPU_CAP_S:-36000}", 1, "test_env_defaults"),
    ("reader_row_not_required", "s", '{ [ -n "$row" ] && [ -s "$OUT/read.json" ]; } ||', "true ||", 1, "test_reader_without_its_row"),
    ("sums_include_state", "s", " ! -path './state/*'", "", 2, "test_happy_path_argv"),
    ("commit_pin_changed", "e", "COMMIT_PIN=${R10RLQ_COMMIT_PIN:-634670657b3d142d44e48e08e51c479476a1a49c}", "COMMIT_PIN=${R10RLQ_COMMIT_PIN:-0000000000000000000000000000000000000000}", 1, "test_env_defaults"),
    ("expect_hold_default_100", "e", "EXPECT_HOLD=${R10RLQ_EXPECT_HOLD:-108}", "EXPECT_HOLD=${R10RLQ_EXPECT_HOLD:-100}", 1, "test_happy_path_argv or test_env_defaults"),
    ("dry_writes_status", "s", 'if [ $DRY = 1 ]; then echo "DRY_MARKER(not written): $*"; return 0; fi', 'if [ $DRY = 1 ]; then echo "$*" >> "$STATUS"; return 0; fi', 1, "test_dry_needs_no_go_file"),
    ("dry_demands_go_file", "s", 'if [ $DRY = 1 ]; then echo "INFO go file absent ($GO): a live run refuses; --dry needs none"; else refuse no_go',
     'if false; then echo "INFO go file absent"; else refuse no_go', 1, "test_dry_needs_no_go_file"),
]


def run_one(name, which, old, new, count, expr, work):
    d = work / name
    if d.exists():
        shutil.rmtree(d)
    (d / "thor").mkdir(parents=True)
    s_txt = SCRIPT.read_text(encoding="utf-8")
    e_txt = ENVF.read_text(encoding="utf-8")
    src = s_txt if which == "s" else e_txt
    n = src.count(old)
    if n != count:
        return {"name": name, "result": "BAD_MUTATION", "found": n, "want": count}
    mut = src.replace(old, new)
    (d / "thor" / SCRIPT.name).write_bytes((mut if which == "s" else s_txt).encode("utf-8"))
    (d / "thor" / ENVF.name).write_bytes((mut if which == "e" else e_txt).encode("utf-8"))
    shutil.copyfile(KIT / "thor" / "thor_label_py.sh", d / "thor" / "thor_label_py.sh")
    env = dict(os.environ)
    env["R10RLQ_SCRIPT"] = str(d / "thor" / SCRIPT.name)
    env["R10RLQ_ENV"] = str(d / "thor" / ENVF.name)
    p = subprocess.run([sys.executable, "-I", "-m", "pytest", "-p", "no:cacheprovider", f"--basetemp={d / 'bt'}", "-q", "-x", "-k", expr, str(HERE / "test_r10rl_queue.py")],
                       env=env, capture_output=True, text=True, encoding="utf-8")
    tail = (p.stdout.strip().splitlines() or [""])[-1]
    shutil.rmtree(d, ignore_errors=True)
    res = "KILLED" if p.returncode == 1 else ("SURVIVED" if p.returncode == 0 else f"ERROR_rc{p.returncode}")
    return {"name": name, "result": res, "tests": expr, "pytest_last_line": tail}


def baseline(work):
    env = dict(os.environ)
    exprs = sorted({m[5] for m in M})
    p = subprocess.run([sys.executable, "-I", "-m", "pytest", "-p", "no:cacheprovider", f"--basetemp={work / 'bt_base'}", "-q", "-k", " or ".join(f"({e})" for e in exprs), str(HERE / "test_r10rl_queue.py")],
                       env=env, capture_output=True, text=True, encoding="utf-8")
    return p.returncode, (p.stdout.strip().splitlines() or [""])[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-baseline", action="store_true")
    a = ap.parse_args()
    work = SCRATCH
    work.mkdir(parents=True, exist_ok=True)
    if not a.skip_baseline:
        rc, last = baseline(work)
        print("BASELINE", rc, last, flush=True)
        if rc != 0:
            print("the named tests are not green on the unmodified script: no mutant can be judged")
            return 2
    todo = [m for m in M if not a.only or m[0] == a.only]
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(lambda m: run_one(m[0], m[1], m[2], m[3], m[4], m[5], work), todo))
    for r in res:
        print(f"{r['result']:10s} {r['name']}", flush=True)
    out = {"n_mutants": len(res), "killed": sum(r["result"] == "KILLED" for r in res), "survived": [r["name"] for r in res if r["result"] == "SURVIVED"],
           "errors": [r for r in res if r["result"] not in ("KILLED", "SURVIVED")], "results": res}
    (HERE / "MUTATION_RESULTS.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"killed {out['killed']} of {out['n_mutants']}; survived {out['survived']}; errors {len(out['errors'])}")
    return 0 if out["killed"] == out["n_mutants"] else 1


if __name__ == "__main__":
    sys.exit(main())
