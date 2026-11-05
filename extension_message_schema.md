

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
  "name": "Alice",
  "phone_masked": "******3210",
  "state": "green|yellow|red|offline"
}
```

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