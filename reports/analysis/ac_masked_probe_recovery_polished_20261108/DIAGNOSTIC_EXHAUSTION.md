# Fitting-only capture of the revised E16 solver exhaustion

The revised smoke stopped after 303.53 seconds during panel-0 fitting, with `ElasticNet candidate uncertified after50 CD blocks`. It produced no panel model, validation prediction or scoring prediction. Both original and revised comparisons remain incomplete. The current shared execution charge is 547.306964 seconds of the original 5,400-second cap.

Root may execute one reviewed, source-frozen diagnostic with a **420-second wall bound**, four CPU cores and the existing absolute session deadline. It reads only the failed run's pinned fitting cache, reference state, masks and structural provenance. It does not read query caches, predictions, selection paths or accuracy tables.

The diagnostic reproduces the exact production ElasticNet call prefix for panel 0. Preserve all targets in the inherited order, group them by their original target-observation masks in first-appearance order, and center the complete grouped target matrix before computing the grouped cross-product. Fallback targets remain in that matrix even though their regression fits are skipped. Preserve the original predictor centers, Gram product, alpha maxima and target-specific zero/four-alpha accepted-warm-start sequence. Use the unchanged production solver and all unchanged numerical acceptance rules.

Skip ridge fitting, graph completion and PCA computation. These do not feed the ElasticNet fitting state: ridge solves operate on copied systems, graph completion follows all ElasticNet calls, and the saved PCA basis does not enter standardized regression inputs. Independently verify saved fitting moments against the pinned originally observed values before fitting.

Stop at the first exception. Bind its traceback frame to the exact production source and function, then extract only allowlisted numeric/string local values: input and final CD states, every completed CD/polish record, iteration/warning/certificate evidence, and the target/alpha/group identity. Never serialize a Python frame or object. Save the exact initial coefficient, centered target, row/source identities and input hashes so the single failing problem can subsequently be reconstructed without another prefix search. Report actual total sweeps, which acceptance checks failed, and whether early-returning calls consumed the block limit.

Successful capture, a different exception, failure to reproduce and timeout are distinct outcomes. A timeout does not establish reproduction. No captured coefficient is automatically adopted, no extra solver step is authorized, and no threshold or scientific comparison changes. Any proposed numerical repair needs separate prospective review. Charge all execution to the existing ledger.

Independent mathematical review found no blocker in this diagnostic scope. Root retains sole launch authority; implementation and exact source review are required before execution.
