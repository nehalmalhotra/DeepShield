

**Monitor WebSocket messages**

Outgoing:

```json
{"type":"status","state":"green|yellow|red","score":0.95,"signals":{}}
```

```json
{"type":"challenge","prompt":"blink_smile"}
```

```json
{"type":"error","detail":"unknown_message_type"}
```

With rooms:

```json
{
  "type": "room_snapshot",
  "room_id": "ABC123",
  "members": [
    {
      "name": "Alice",
      "member_id": "9f2c1ab40e77",
      "phone_masked": "******3210",
      "state": "green|yellow|red|offline|stale",
      "last_seen": 1234567890
    }
  ]
}
```

```json
{
  "type": "member_update",
  "member_id": "9f2c1ab40e77",
  "name": "Alice",
  "phone_masked": "******3210",
  "state": "green|yellow|red|offline"
}
```

`member_id` is the stable participant identity and the only key clients may
use to reconcile roster entries. `name` and `phone_masked` are display-only;
masked phone suffixes are not unique.

Incoming messages remain:

```json
{"type":"frame","frame":"<data URL>","debug_score":0.7}
```

```json
{"type":"challenge_response","passed":true}
```

The `debug_score` field is honored only when `DEBUG_METRICS` is enabled. A deliberate decision was to use the enrolled user’s phone as the call-session name fallback for older records that lack a stored `name`.

Completed: *REST routes* (3/5)

Made changes.