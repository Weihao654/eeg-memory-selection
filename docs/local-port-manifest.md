# Local derivation manifest

These source files are from the existing project workspace; this manifest preserves file-level source identity and classifies the port.

- experiments\ND-036\worker.py -> experiments\sleepedf_random_small\worker.py
  source_sha256: dc60ff8cef03e246de413a00862034237a130935fc1713aee931017e5dcaa693
  repository_sha256: afb53176a1bfc14710fc548f7bf56eee21e56e2311f8a9d3fac18db7def1f019
  note: path-only adaptation; model and update logic retained
- experiments\ND-036\support.py -> experiments\sleepedf_random_small\support.py
  source_sha256: 22a5d507241131eb01d96d83338850c0fedf8c31b651e0270c67d1a5575035da
  repository_sha256: 7edc239137e8ab7ca652f677455b288b2ba968e4d536cfb3d481544917b1103b
  note: replaced with isolated repository and run-directory paths
- experiments\ND-036\supervise.py -> experiments\sleepedf_random_small\supervise.py
  source_sha256: b1665c81c4419478a6a6a88f7c3432ef4e6686a105ef0c4597485543754921da
  repository_sha256: 53e2755001abe318dd827b01c6474d795ad4e630fa8fedf858cf27315e8283ce
  note: single bounded child watchdog, run-local logs
- experiments\ND-036\launch.py -> experiments\sleepedf_random_small\launch.py
  source_sha256: ba8dd8a8dcaa77b7702176099861be2e0498b005ac19ebcd4b70cdd85f02ef22
  repository_sha256: 5f462d3da0ca8fc3deab8f329baaa9c1ab15ac968846c63802d14d1bd625d08d
  note: CLI, external data root and new-run guard; GPU preflight only on launch
- experiments\ND-029\loader.py -> experiments\sleepedf_random_small\data_loader.py
  source_sha256: 80abce18d4823ab85bf6bbcc65424a19367a08d8e77279297c552dcbd2cd71da
  repository_sha256: ff32e7055436486d750f54025a15e0224304cf12a525de470473d72e2b009534
  note: external data-root and index/cache path adapter
- experiments\ND-035\math_contract.py -> experiments\sleepedf_random_small\math_contract.py
  source_sha256: fa71d1fd3bb57128bd72ee898deb4fa9c66f8f9c521d55a68564de4c5377ca54
  repository_sha256: fa71d1fd3bb57128bd72ee898deb4fa9c66f8f9c521d55a68564de4c5377ca54
  note: byte-for-byte copied validity-weighted loss multiplier

The run-local report generator was newly written for this repository and has no copied source file.
