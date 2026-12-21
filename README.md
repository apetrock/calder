# calder

*Named for Alexander Calder (1898–1976).*

Composable Barnes-Hut treecode engine over `arp`, fast winding numbers, regularized Biot-Savart vortex flows, Cauchy tangent-point fields, and Tree-HSS / $\mathcal{O}(N r^2)$ ULV hierarchical solvers.

## Key Features

- **Treecodes**: `TreecodeKernel`, reusable `SourceHierarchy`, and swappable `OpeningRule` policies (`BvhPolicy`, `CovDirPolicy`, `ExcludeBoxOpening`) plus exact $\varepsilon = 0$ oracle mode.
- **Field integrators**: `fast_winding` (Barill et al. 2018), regularized Biot-Savart / `vortex_force`, and `TangentPointFilamentField`.
- **Tree-HSS (`calder::hss`)**: `HssTree`, `HssUlvFactor`, randomized interpolative decomposition, and fast algebraic solves.
- **Optional `asawa` feature**: enables `asawa`-backed hierarchy builders and the `export_calder_toy` example.

## Usage

```toml
[dependencies]
calder = { git = "https://github.com/apetrock/calder" }
# Optional asawa integration:
# calder = { git = "https://github.com/apetrock/calder", features = ["asawa"] }
```

## Live Demos

Try `fast winding`, `vortex`, and `tangent point` live in WebGPU:
<https://apetrock.github.io/#/libgaudi/calder/fast-winding>

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
