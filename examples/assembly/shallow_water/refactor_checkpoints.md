# Refactor Checkpoints (Physics-Agnostic Solver)

Goal: organize code so main/utilities/RK4 are physics-agnostic, while assembly and physics are easy to swap.

## Workflow Rules
- Apply one phase at a time.
- Keep each phase compilable before moving on.
- Commit at the end of each phase to allow clean rollback.

Suggested checkpoint command after each phase:

```bash
git add examples/assembly/shallow_water
git commit -m "shallow_water refactor: phase <N> - <short description>"
```

Rollback to previous checkpoint:

```bash
git reset --hard <commit_sha>
```

## Phase Plan

### Phase 1: Utilities decoupling (current)
- Generalize utility templates to accept generic PhysicsType instead of AdvectionPhysics.
- Keep behavior unchanged.

Note: physics interface concepts are colocated in physics_utilities.hpp.

### Phase 2: Assembly decoupling
- Change DGAssembly to depend on a generic PhysicsType template parameter.
- Keep AdvectionPhysics as first concrete implementation.

### Phase 3: Main orchestration cleanup
- Extract run pipeline helpers so main only orchestrates config, factory creation, and run dispatch.

### Phase 4: Integrator and policy separation
- Keep RK4 integrator time-stepping only.
- Move CFL policy helper to utility/policy layer.

### Phase 5: Naming and portability cleanup
- Remove advection-specific naming from reusable helpers and output prefixes.
- Align include guards and comments with shallow_water/generic usage.

### Optional Phase 6: Utilities split
- Split helpers into:
	- runtime_utilities.hpp (config, mesh, snapshots, exports, reporting)
	- physics_utilities.hpp (state projection and physics adapters)
- Keep utilities.hpp as umbrella compatibility include.
