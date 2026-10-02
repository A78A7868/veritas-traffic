# Ethics, privacy, and compliance

## Scope statement

VERITAS counts vehicles. It does **not** identify vehicles, read licence plates, recognise faces, track individuals across cameras, or support enforcement. Nothing in the design or the released artefacts is intended to enable those uses, and the system stores no data that would make them possible.

## Privacy by architecture

After a one-time setup fetch of model weights and sample clips, the system runs **entirely offline**. Inference happens on the local machine; no frames, crops, or telemetry leave it. This is a compliance property, not a convenience: data that is never transmitted cannot be intercepted, retained by a third party, or subpoenaed from one.

## What is retained

| retained | not retained |
|---|---|
| crossing events: frame index, timestamp, track ID, class, direction, confidence | video frames |
| aggregate counts per class and direction | image crops of any kind |
| anonymised scene telemetry (blur, contrast, track statistics) | faces, licence plates, any biometric or identifying feature |
| run metadata: model, device, FPS | any cross-camera identifier |

Track IDs are per-clip, reset between runs, and carry no meaning outside the clip that produced them. They are not re-identification handles.

## Regulatory position

- **India, DPDP Act 2023.** The system is designed so that no personal data is processed: outputs are aggregate counts and image-quality statistics. Any deployment that records real footage must document its lawful basis, retention period, and notice separately — that obligation attaches to the footage, not to this software.
- **EU, GDPR Art. 5.** Data minimisation and purpose limitation are satisfied structurally: the pipeline discards frames after processing and persists only counts and derived statistics. Relevant if any EU-sourced footage is used.
- **Public-space recording.** Rules for filming public roads vary by jurisdiction. Any self-captured clip added to this repo requires a location note and a statement of the permission under which it was filmed.

## Dataset licensing

- Sample clips ship from `supervision`'s public asset set and are used under their terms.
- VisDrone and UA-DETRAC, if used for fine-tuning in later phases, are **research / non-commercial** — those terms are honoured and cited, and no derived weights are released under a more permissive licence than the data allows.
- No dataset is redistributed through this repo. `scripts/fetch_assets.py` fetches from the original sources.

## Dual-use

Vehicle counting is infrastructure measurement. The same detection backbone could be pointed at people, and VERITAS deliberately does not ship that path: the class filter is restricted to vehicle classes in `veritas.config.VEHICLE_CLASSES` and rejects non-vehicle class ids with an explicit error rather than silently accepting them (`tests/test_config.py::test_run_config_rejects_non_vehicle_class`).

## Release statement for the paper

> The system processes video locally and retains only aggregate counts and anonymised image-quality statistics; no frames, crops, or identifying features are stored or transmitted. It performs vehicle counting only and provides no identification, re-identification, or enforcement capability. Sample data is used under its original licence and is not redistributed.
