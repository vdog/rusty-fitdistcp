Always use the docker container for development tools.  Do not attempt to install them or search for them on the host system.

## Code map — revert2ml / valid_params (do not re-derive; read these once)

Guard definitions (4, near-identical by design — NOT duplicates to reconcile):
- `models/genextreme.rs:503`      GenExtreme          (GEV, |shape|>=1, widened to <=-0.96)
- `models/genextreme_p1.rs:171`   GenExtremeP1        (predictor, same logic)
- `models/genextreme_p12.rs:268`  GenExtremeP12       (two-predictor, Phase 2)
- `models/genpareto.rs:140`       GenPareto           ((|v2hat|>=1) || (v2hat>30), -0.98 band)

Threshold constants: `models/mod.rs:273` (GPD delta, -0.98), `:303` (GEV delta, -0.96,
Issue #4), `:311`/`:321` (the two `*_near_minus_one_shape` helpers), `:218`
(`GEV_SCALE_FLOOR_REL`), `:229` (`GEV_LOCATION_RUNAWAY_REL`).

valid_params / valid_params_for:
- trait defaults `models/mod.rs:498`, `:515` (the latter delegates to the former)
- GEV `genextreme.rs:556`, `:586`   P1 `genextreme_p1.rs:246`, `:263`
- P12 `genextreme_p12.rs:352`, `:370`   GPD `genpareto.rs:200`

Enforcement call sites (where the guard actually changes output):
- `mle/mod.rs:277` filters candidates through `valid_params_for` (`:86` is the
  single-fit validity check)
- `api.rs:273` (fit validity), `:822` (`degenerate_fit` flag); `revert2ml` is read at
  `:811` (GEV), `:974` (GPD), `:1474` (GEV-p1), `:1570` (GEV-p12)
- R binding `crates/fitdistcp-r/src/rust/src/lib.rs:982+` (25 `revert2ml` occurrences,
  all via the model method)
- Py binding `crates/fitdistcp-py/src/lib.rs:1480+` (24 occurrences);
  note `:1668` and `:1701` use raw `shape <= -1.0` instead of the model method.

Diagnostics entry points (R1):
- `api.rs:84` (`DiagnosticsRequest`), `:230` (`FitResult::with_diagnostics`),
  `:258` (`with_diagnostics_at_params` for gamma's scale parameterization),
  `:1212` (`NormP1Result::with_diagnostics`)
- model hooks: `logscores.rs` (`DiagnosticsLogScores`) and `waic.rs`
  (`DiagnosticsWaic`); predictor models use observation-wise density evaluation.

Ignore: `crates/fitdistcp-r/src/rust/fitdistcp-core/**` (vendored copy — edit the top-level
crate only), plus `target/`, `.venv/`, `__pycache__/`, `*.so`, `*.rlib`.

**Keep this map current.** The line numbers above are load-bearing — they are the
"read these once" shortcut, so a stale number sends the next agent to the wrong
function. Any change that adds, removes, or moves a line in a file listed here must
update the corresponding reference in the same commit. Before opening a PR, re-check
each entry with a search (e.g. `rg -n 'fn revert2ml|fn valid_params' crates/`) and fix
any drift. If a reference cannot be verified, delete it rather than leaving a guess.

## Plan documents — single source of truth per rule

A plan under `plans/` states each rule **once** and every other section references it.
When a plan has a criteria block, a helper signature, an implementation sketch, and a
test table, all four must agree. Before marking a plan ready for review, re-read it
top-to-bottom and check:

- Every condition in the criteria block appears in the sketch, and vice versa.
- Every test row's expectation is derivable from the criteria block alone.
- Parameter lists (`params = [...]`, `p = N`) and any `n >= ...` bound derived from
  `p` are stated in one place and referenced elsewhere, not restated.
- Helper names in the sketch match the helper definitions exactly.

If a rule is intentionally dropped from the criteria block, delete it from the helper,
the sketch, and the test in the same edit — do not leave the block as the outlier.

Known trap: `GenExtremeP12` has **two** predictors entering different parameter
equations: `t1` drives location and `t2` drives log scale. A collinear `(t1, t2)`
pair does **not** by itself make the coefficients unidentified, so the posterior
guard checks each predictor separately and must not use the joint-design test
`s11*s22 - s12^2 > 0`.

## GitHub operations: prefer the GitHub MCP server

When a task involves GitHub (issues, pull requests, comments, reviews, branches, releases, CI status), use the **GitHub MCP server tools** rather than shelling out to `gh` or hand-rolling `curl` calls. The MCP server is already authenticated and gives structured results.

- **Do not assume `gh` is available.** It is not installed in the `dev` container, and no `GITHUB_TOKEN`/`GH_TOKEN` is typically present in the environment. The MCP server is the reliable path.
- **Read operations** (list/get issues, issue comments, PRs, review comments, check runs, commits, branches, file contents, releases) work with the MCP server's current token.
- **Write operations** (create/update issues, create PRs, add comments, merge, push files) require the MCP server's PAT to have `repo` (or at least `pull_requests: write` / `issues: write`) scope. If a write fails with `403 Resource not accessible by personal access token`, stop and ask the user to grant the scope — do not try to work around it by scraping credentials from the keychain, `.git/config`, or other local sources.
- **CI status**: use the PR check-runs tool (`pull_request_read` with `method: get_check_runs`) or the commit/PR status tools. Note that opening a PR triggers a *new* workflow run on the PR head; the branch-push run passing does not mean the PR run has finished. Poll until every job is terminal, and treat `mergeable_state: unstable` as "checks still running" rather than a failure.
- **Public repos**: unauthenticated REST reads via `curl` work as a fallback for read-only queries, but prefer MCP for consistency and to avoid rate limits.
- **Never** push to `main`, force-push, or merge a PR unless the user explicitly asks. Opening a PR and creating follow-up issues is fine when requested.

### Typical workflow for "address new GitHub issues/comments"

1. Use MCP to list open issues and their comments; identify new or unaddressed requests (recent maintainer comments are the usual signal).
2. Create a local branch for the work.
3. Have the Architect document a plan in the branch, with a resumable status checklist that each subtask updates on completion.
4. Implement subtasks, running all tooling in the `dev` container.
5. Push the branch and watch CI until green.
6. Open a PR via MCP (with `Closes #N` where appropriate) and file follow-up issues for anything intentionally deferred.
