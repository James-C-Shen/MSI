# Recoverability target locators

A target locator identifies which mention is attacked without disclosing its raw
value. `request_only` supplies hashed mention/entity references, canonical
category, action, transform strategy, emission status, and task role.

`masked_source` additionally supplies a local source excerpt. The target span is
replaced with `<TARGET>` and other sensitive spans with `<PRIVATE>`. If masking
cannot prove the raw target absent, it fails closed to a withheld-context marker.

Locator modes change attacker knowledge `K`; request-only and masked-source
results therefore require separate reporting and calibration.
