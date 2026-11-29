# Recon: face match (branch deepfake-new)

## Section 1 — Environment
```
﻿branch: deepfake-new
--- status
--- log
aa852c3 Merge remote-tracking branch 'origin/deepfake-new' into deepfake-new
f0982d8 Add call functionality and gaze challenges
3cbc03b pin the new protocol fields in the doc test
c261d59 in-call challenge timing from server
6124a65 challenge carries remaining time
--- python
Python 3.10.11

--- pip
Package                 Version
----------------------- -----------
dlib                    20.0.1
face-recognition        1.3.0
face_recognition_models 0.3.0
fastapi                 0.111.0
fastapi-cli             0.0.24
mediapipe               0.10.14
numpy                   1.26.4
opencv-contrib-python   4.11.0.86
opencv-python           4.9.0.80
pillow                  10.3.0
pytest                  8.2.0
pytest-asyncio          0.23.7
setuptools              65.5.0
```

## Section 2 — Baseline tests (python -m pytest -q -rs, run before Section 4 install)
```
﻿.................................s...................................... [ 47%]
........................................................................ [ 94%]
.........                                                                [100%]
=========================== short test summary info ===========================
SKIPPED [1] tests\test_cv_engine.py:80: No real face image is bundled in this repo (checked: no detectable face in frontend/src/assets/hero.png). The extract_landmarks() conversion logic itself is already covered deterministically by the synthetic-shape tests above. Drop a real face photo at tests/fixtures/face.jpg to exercise the actual MediaPipe model end to end and un-skip this test.
152 passed, 1 skipped in 11.82s
```

## Section 3 — Code

### 3a. ml_signals.py

#### backend/ml_signals.py (whole file)
```
1: # STUB — owned by Section 3, returns placeholder data so the backend runs
2: # standalone. Do not implement real CV/ML here.
3: #
4: # Real version (Section 3) will compute actual 128-d face-recognition
5: # encodings for compute_encoding() and run the real anomaly-detection
6: # ensemble (face match / GenConViT / geometry) for score_frame(). The
7: # backend must import ONLY the two functions below — it never touches
8: # face_recognition, dlib, or any model directly.
9: 
10: ENCODING_DIM = 128
11: _FIXED_ENCODING_VALUE = 0.1
12: 
13: 
14: def compute_encoding(frame_bgr):
15:     """STUB. Real version = 128-d face encoding.
16: 
17:     Returns a fixed 128-float vector so identity-consistency checks
18:     (distance between encodings) always pass against themselves.
19:     """
20:     return [_FIXED_ENCODING_VALUE] * ENCODING_DIM
21: 
22: 
23: def score_frame(frame_bgr, baseline=None):
24:     """STUB. Real version scores a frame against the enrolled baseline
25:     using face-match, GenConViT, and geometry signals.
26: 
27:     Returns a fixed high-confidence "green" score so the escalation state
28:     machine and monitoring pipeline can be exercised end-to-end.
29:     """
30:     return {
31:         "score": 0.95,
32:         "signals": {
33:             "face_match": 0.96,
34:             "genconvit": 0.94,
35:             "geometry": 0.93,
36:         },
37:         "state": "green",
38:     }
```

### 3b. backend/api/main.py

#### backend/api/main.py (lines 1109-1298)
```python
1109: async def call_monitor(websocket: WebSocket, token: str = Query(...)):
1110:     """Live per-frame monitoring during a call. Feeds ml_signals.score_frame()
1111:     results through the call session's EscalationTracker; emits status/challenge
1112:     messages; accepts challenge_response and re-evaluates.
1113: 
1114:     The tracker belongs to the call token, so reconnecting with the same token
1115:     resumes the existing state, any pending challenge, and its deadline -- a
1116:     deadline that lapsed while disconnected is resolved as a failed challenge
1117:     before the first status message goes out.
1118:     """
1119:     call_session = get_call_session(token)
1120:     if call_session is None:
1121:         revoked = get_call_session(token, include_revoked=True)
1122:         await websocket.close(code=4403 if revoked else 4401)
1123:         return
1124: 
1125:     await websocket.accept()
1126:     tracker = _call_tracker(call_session)
1127:     _expire_stale_challenge(call_session, tracker)
1128:     room_id = call_session.get("room_id")
1129: 
1130:     if room_id:
1131:         room = rooms.get_room(room_id)
1132:         member = room["members"].get(_member_id(call_session)) if room else None
1133:         if member is not None:
1134:             member["ws"] = websocket
1135:             member["state"] = tracker.state
1136:             member["last_seen"] = time.time()
1137:             room["last_activity"] = member["last_seen"]
1138:             await websocket.send_json({
1139:                 "type": "room_snapshot",
1140:                 "room_id": room_id,
1141:                 "self_member_id": member["member_id"],
1142:                 "members": rooms.snapshot(room_id),
1143:             })
1144:             await rooms.broadcast(room_id, _member_update_message(member),
1145:                                   exclude_member_id=member["member_id"])
1146: 
1147:     # A challenge whose deadline lapsed while disconnected has just resolved
1148:     # to RED, which revokes the token exactly as it would mid-call.
1149:     if tracker.state == escalation.RED:
1150:         await _revoke_call_session(call_session, websocket)
1151:         return
1152: 
1153:     # Opening status: green on a fresh connection, and wherever the call
1154:     # session already stood on a reconnect.
1155:     await websocket.send_json({
1156:         "type": "status",
1157:         "state": tracker.state,
1158:         "score": None,
1159:         "signals": None,
1160:     })
1161:     if call_session.get("challenge_prompt"):
1162:         # Re-issued on reconnect: timeout_seconds is still the configured
1163:         # window, and remaining_seconds is what is actually left of it, since
1164:         # the deadline runs from when the challenge was first issued.
1165:         await websocket.send_json(challenge_message(
1166:             call_session["challenge_prompt"],
1167:             started_at=call_session.get("challenge_started_at"),
1168:         ))
1169: 
1170:     try:
1171:         while True:
1172:             receive_timeout = None
1173:             if call_session.get("challenge_started_at") is not None:
1174:                 receive_timeout = CHALLENGE_TIMEOUT_SECONDS - (
1175:                     time.time() - call_session["challenge_started_at"]
1176:                 )
1177: 
1178:             try:
1179:                 if receive_timeout is not None and receive_timeout <= 0:
1180:                     raise asyncio.TimeoutError
1181:                 if receive_timeout is None:
1182:                     msg = await websocket.receive_json()
1183:                 else:
1184:                     msg = await asyncio.wait_for(
1185:                         websocket.receive_json(), timeout=receive_timeout
1186:                     )
1187:             except asyncio.TimeoutError:
1188:                 new_state = tracker.challenge_response(False)
1189:                 _clear_challenge(call_session)
1190: 
1191:                 if new_state == escalation.RED:
1192:                     await _revoke_call_session(call_session, websocket)
1193:                     return
1194: 
1195:                 await _update_room_member(call_session, websocket, new_state)
1196:                 await websocket.send_json({
1197:                     "type": "status",
1198:                     "state": new_state,
1199:                     "score": None,
1200:                     "signals": None,
1201:                 })
1202:                 continue
1203: 
1204:             mtype = msg.get("type")
1205: 
1206:             if mtype == "frame":
1207:                 frame = _decode_frame(msg.get("frame", ""))
1208:                 result = ml_signals.score_frame(frame, baseline=None)
1209:                 if _debug_metrics_enabled() and isinstance(msg.get("debug_score"), (int, float)):
1210:                     result = {**result, "score": float(msg["debug_score"])}
1211:                 state = tracker.feed_score(result)
1212:                 call_session["last_score"] = result.get("score")
1213: 
1214:                 if state == escalation.RED:
1215:                     await _revoke_call_session(
1216:                         call_session, websocket,
1217:                         result.get("score"), result.get("signals"),
1218:                     )
1219:                     return
1220: 
1221:                 await _update_room_member(call_session, websocket, state)
1222: 
1223:                 await websocket.send_json({
1224:                     "type": "status",
1225:                     "state": state,
1226:                     "score": result.get("score"),
1227:                     "signals": result.get("signals"),
1228:                 })
1229: 
1230:                 should_challenge = (
1231:                     state == escalation.YELLOW and
1232:                     tracker.challenge_pending and
1233:                     call_session.get("challenge_prompt") is None
1234:                 )
1235:                 if state == escalation.GREEN and call_session.get("challenge_prompt") is None:
1236:                     should_challenge = (
1237:                         time.time() - tracker.last_challenge_at >= CHALLENGE_INTERVAL_SECONDS
1238:                     )
1239: 
1240:                 if should_challenge:
1241:                     tracker.last_challenge_at = time.time()
1242:                     call_session["challenge_prompt"] = random.choice(sessions.PROMPTS)
1243:                     call_session["challenge_started_at"] = tracker.last_challenge_at
1244:                     await websocket.send_json(challenge_message(call_session["challenge_prompt"]))
1245: 
1246:             elif mtype == "challenge_response":
1247:                 active_challenge_prompt = call_session.get("challenge_prompt")
1248:                 asserted = msg.get("passed")
1249: 
1250:                 # A client NEVER decides whether it passed its own liveness
1251:                 # challenge. `passed` is honoured only behind the same debug
1252:                 # gate as debug_score; in any other configuration the field is
1253:                 # ignored outright and the frames are what decide.
1254:                 if asserted is not None and _debug_metrics_enabled():
1255:                     logger.warning("challenge_response.passed honoured (debug)")
1256:                     passed = bool(asserted)
1257:                 else:
1258:                     # Evaluate the supplied frames against the active challenge
1259:                     # via cv_engine (real, Section 2). No frames, no pass.
1260:                     response_frames = msg.get("frames") or []
1261:                     landmarks_seq = []
1262:                     for f in response_frames:
1263:                         frame = _decode_frame(f)
1264:                         landmarks = cv_engine.extract_landmarks(frame) if frame is not None else None
1265:                         if landmarks is not None:
1266:                             landmarks_seq.append(landmarks)
1267: 
1268:                     passed = bool(active_challenge_prompt) and cv_engine.validate_prompt(
1269:                         active_challenge_prompt, landmarks_seq
1270:                     )
1271: 
1272:                 new_state = tracker.challenge_response(bool(passed))
1273:                 _clear_challenge(call_session)
1274: 
1275:                 if new_state == escalation.RED:
1276:                     await _revoke_call_session(call_session, websocket)
1277:                     return
1278: 
1279:                 await _update_room_member(call_session, websocket, new_state)
1280: 
1281:                 await websocket.send_json({
1282:                     "type": "status",
1283:                     "state": new_state,
1284:                     "score": None,
1285:                     "signals": None,
1286:                 })
1287: 
1288:             else:
1289:                 await websocket.send_json({"type": "error", "detail": "unknown_message_type"})
1290: 
1291:     except WebSocketDisconnect:
1292:         pass
1293:     except Exception:
1294:         pass
1295:     finally:
1296:         await _mark_room_member_offline(call_session, websocket)
1297: 
1298: 
```

#### backend/api/main.py (lines 634-689)
```python
634: def _do_join_verify(phone, frames, gaze_session_id=None):
635:     """Verify the caller's face against their enrolled baseline once more,
636:     then issue a short-lived call_token for /call/monitor and /call/signal.
637: 
638:     Gated FIRST on a 2-dot gaze-following check: gaze_session_id must name
639:     a gaze session (created via /enroll/gaze-challenge?dot_count=2, then
640:     fully revealed + verified via /enroll/gaze-reveal + /enroll/gaze-verify)
641:     that has already passed every dot. Join fails outright if that's
642:     missing/expired/incomplete/failed — the existing frames-based face
643:     check still runs afterward as before.
644:     """
645:     gaze_session = sessions.SESSIONS.get(gaze_session_id) if gaze_session_id else None
646: 
647:     if gaze_session is not None:
648:         sessions.assert_owner(gaze_session, phone)
649: 
650:     if not sessions.is_gaze_session(gaze_session) or sessions.is_expired(gaze_session):
651:         return {"ok": False, "detail": "gaze_check_failed"}
652: 
653:     if not sessions.gaze_step_passed(gaze_session):
654:         return {"ok": False, "detail": "gaze_check_failed"}
655: 
656:     # A user who verified an OTP but never enrolled has a record with no
657:     # face_encoding — that is "not enrolled" just as much as no record.
658:     user = users_collection.find_one({"phone": phone})
659:     if user is None or not user.get("face_encoding"):
660:         raise HTTPException(status_code=404, detail="not_enrolled")
661: 
662:     if frames:
663:         frame = _decode_frame(frames[0])
664:         if frame is not None:
665:             landmarks = cv_engine.extract_landmarks(frame)
666:             if landmarks is None:
667:                 return {"ok": False, "detail": "No face landmarks detected"}
668: 
669:     _evict_expired_call_tokens()
670:     call_token = uuid4().hex
671:     tracker = EscalationTracker()
672:     tracker.last_challenge_at = time.time()
673:     CALL_TOKENS[call_token] = {
674:         "phone": phone,
675:         "member_id": ensure_member_id(user, phone),
676:         "name": user.get("name"),
677:         "room_id": None,
678:         "created": time.time(),
679:         # Escalation state lives on the call session, not on the monitor
680:         # socket, so a dropped/re-opened socket resumes where it left off
681:         # instead of silently restarting at green.
682:         "tracker": tracker,
683:         "challenge_prompt": None,
684:         "challenge_started_at": None,
685:         "revoked": False,
686:     }
687:     return {"ok": True, "call_token": call_token}
688: 
689: 
```

#### backend/api/main.py (lines 430-574)
```python
430: def _do_verify_prompt(phone, session_id, prompt_index, frames, timestamps,
431:                        monitor_frames, monitor_timestamps, reveal_shown_at):
432:     """Runs `def` (threadpool) — this does frame decode + real CV work
433:     (cv_engine, Section 2) + stubbed ML work (ml_signals, Section 3),
434:     never `async def`."""
435:     session = sessions.get_session(session_id) if session_id else None
436: 
437:     if session_id is not None and session is None:
438:         return {"ok": False, "detail": "invalid_session"}
439: 
440:     if session is not None:
441:         sessions.assert_owner(session, phone)
442:         if prompt_index is None or not (0 <= prompt_index < len(session["prompts"])):
443:             return {"ok": False, "detail": "invalid_session"}
444:         prompt = session["prompts"][prompt_index]
445:     else:
446:         return {"ok": False, "detail": "invalid_session"}
447: 
448:     if not frames:
449:         return {"ok": False, "detail": "No frames received"}
450: 
451:     # ── Extract landmarks per frame via cv_engine (real MediaPipe now) ──────
452:     landmarks_sequence = []
453:     candidate_frames = []
454:     ts_sequence = []
455: 
456:     for idx, dataurl in enumerate(frames):
457:         frame = _decode_frame(dataurl)
458:         if frame is None:
459:             continue
460: 
461:         landmarks = cv_engine.extract_landmarks(frame)
462:         ts = timestamps[idx] if idx < len(timestamps) else idx * 150
463: 
464:         if landmarks is not None:
465:             landmarks_sequence.append(landmarks)
466:             candidate_frames.append(frame)
467:             ts_sequence.append(ts)
468: 
469:     if len(landmarks_sequence) == 0:
470:         return {"ok": False, "detail": "No face landmarks detected"}
471: 
472:     if _debug_metrics_enabled():
473:         _log_debug_metrics(prompt, landmarks_sequence, ts_sequence)
474: 
475:     # ── Monitor-frame continuity + identity checks ─────────────────────────
476:     if monitor_frames:
477:         monitor_present_flags = []
478:         monitor_ts = []
479:         encodings_this_batch = []
480: 
481:         for i, dataurl in enumerate(monitor_frames):
482:             ts = monitor_timestamps[i] if i < len(monitor_timestamps) else None
483:             monitor_ts.append(ts)
484: 
485:             frame = _decode_frame(dataurl)
486:             if frame is None:
487:                 monitor_present_flags.append(False)
488:                 continue
489: 
490:             landmarks = cv_engine.extract_landmarks(frame)
491:             monitor_present_flags.append(landmarks is not None)
492: 
493:             if landmarks is not None:
494:                 encodings_this_batch.append(ml_signals.compute_encoding(frame))
495: 
496:         sessions.check_monitor_continuity(session, monitor_ts, monitor_present_flags)
497: 
498:         if encodings_this_batch:
499:             # one representative encoding per verify-prompt call, like before
500:             session["monitor_encodings"].append(encodings_this_batch[len(encodings_this_batch) // 2])
501:             sessions.check_identity_consistency(session)
502: 
503:     # ── Liveness validation via cv_engine (real, Section 2) ─────────────────
504:     liveness_ok = cv_engine.validate_prompt(prompt, landmarks_sequence, ts_sequence)
505: 
506:     reaction_ms = _compute_reaction_ms(prompt, landmarks_sequence, ts_sequence, reveal_shown_at)
507: 
508:     if not liveness_ok:
509:         sessions.record_prompt_result(session, prompt, False, reaction_ms)
510:         return _finalize_response(False, f"Liveness failed for prompt: {prompt}", session, prompt_index, phone)
511: 
512:     # ── Face-match via the ML stub ──────────────────────────────────────────
513:     encodings = [ml_signals.compute_encoding(f) for f in candidate_frames]
514:     mean_enc = _mean_encoding(encodings)
515: 
516:     user = users_collection.find_one({"phone": phone}) if phone else None
517: 
518:     if user and user.get("face_encoding"):
519:         stored = user["face_encoding"]
520:         distance = sessions.l2_distance(stored, mean_enc)
521:         face_match = bool(distance < sessions.IDENTITY_MAX_DISTANCE)
522:         final_ok = bool(face_match and liveness_ok)
523: 
524:         users_collection.update_one(
525:             {"phone": phone},
526:             {"$push": {
527:                 "liveness_sessions": {
528:                     "prompt": prompt,
529:                     "distance": float(distance),
530:                     "face_match": face_match,
531:                     "liveness_ok": liveness_ok,
532:                     "ok": final_ok,
533:                     "timestamp": datetime.utcnow(),
534:                 }
535:             }},
536:         )
537: 
538:         sessions.record_prompt_result(session, prompt, final_ok, reaction_ms)
539: 
540:         detail = "Liveness and face match passed" if final_ok else "Face match failed"
541:         return _finalize_response(final_ok, detail, session, prompt_index, phone, extra={
542:             "distance": float(distance),
543:             "face_match": face_match,
544:             "liveness_ok": liveness_ok,
545:         })
546: 
547:     else:
548:         # First enrollment for this phone. The record already exists (it was
549:         # created at verify-otp time with the user's name), so this ADDS the
550:         # enrollment fields to it rather than inserting a second record.
551:         enrollment = {
552:             "face_encoding": list(mean_enc),
553:             "baseline": {"reaction": 0.4},
554:             "liveness_sessions": [{
555:                 "prompt": prompt,
556:                 "liveness_ok": True,
557:                 "ok": True,
558:                 "timestamp": datetime.utcnow(),
559:             }],
560:         }
561: 
562:         if user is None:
563:             users_collection.insert_one({"phone": phone, "name": None, **enrollment})
564:         else:
565:             users_collection.update_one({"phone": phone}, {"$set": enrollment})
566: 
567:         sessions.record_prompt_result(session, prompt, True, reaction_ms)
568: 
569:         return _finalize_response(True, "Baseline enrolled", session, prompt_index, phone, extra={
570:             "face_match": True,
571:             "liveness_ok": True,
572:         })
573: 
574: 
```

Helpers touching encodings/escalation/face_match:

#### backend/api/main.py (lines 575-585)
```python
575: def _mean_encoding(encodings):
576:     if not encodings:
577:         return [0.0] * ml_signals.ENCODING_DIM
578:     dim = len(encodings[0])
579:     sums = [0.0] * dim
580:     for enc in encodings:
581:         for i, v in enumerate(enc):
582:             sums[i] += v
583:     return [s / len(encodings) for s in sums]
584: 
585: 
```

#### backend/api/main.py (lines 601-633)
```python
601: def _finalize_response(ok, detail, session, prompt_index, phone, extra=None):
602:     resp = {"ok": ok, "detail": detail}
603:     if extra:
604:         resp.update(extra)
605:     resp.setdefault("liveness_ok", ok)
606:     resp.setdefault("face_match", ok)
607: 
608:     if session is not None:
609:         flags = sessions.session_flags(session)
610:         resp["session"] = flags
611: 
612:         if sessions.is_last_prompt(session, prompt_index):
613:             summary = {
614:                 "session_prompts": session["prompt_results"],
615:                 "continuity_ok": flags["continuity_ok"],
616:                 "identity_consistent": flags["identity_consistent"],
617:                 "timestamp": datetime.utcnow(),
618:             }
619:             if phone:
620:                 users_collection.update_one(
621:                     {"phone": phone},
622:                     {"$push": {"liveness_sessions": summary}},
623:                 )
624:             print(f"SESSION FINALIZED: continuity_ok={flags['continuity_ok']}, "
625:                   f"identity_consistent={flags['identity_consistent']}")
626: 
627:             if not flags["continuity_ok"] or not flags["identity_consistent"]:
628:                 resp["ok"] = False
629:                 resp["detail"] = "session_integrity_failed"
630: 
631:     return resp
632: 
633: 
```

#### backend/api/main.py (lines 1045-1074)
```python
1045: def _call_tracker(call_session):
1046:     """The call session's EscalationTracker, created on first use.
1047: 
1048:     Sessions minted by /call/join-verify always carry one; this also covers
1049:     sessions built directly (tests, future call-token sources).
1050:     """
1051:     tracker = call_session.get("tracker")
1052:     if tracker is None:
1053:         tracker = EscalationTracker()
1054:         tracker.last_challenge_at = time.time()
1055:         call_session["tracker"] = tracker
1056:     return tracker
1057: 
1058: 
1059: def _clear_challenge(call_session):
1060:     call_session["challenge_prompt"] = None
1061:     call_session["challenge_started_at"] = None
1062: 
1063: 
1064: def _expire_stale_challenge(call_session, tracker):
1065:     """Resolve, as failed, a challenge whose deadline passed while the
1066:     monitor socket was disconnected. Returns True if one was resolved."""
1067:     started_at = call_session.get("challenge_started_at")
1068:     if started_at is None or time.time() - started_at < CHALLENGE_TIMEOUT_SECONDS:
1069:         return False
1070:     tracker.challenge_response(False)
1071:     _clear_challenge(call_session)
1072:     return True
1073: 
1074: 
```

### 3c. users_collection references
- backend/api/main.py:29:from database.mongo import users_collection
- backend/api/main.py:361:    users_collection.update_one({"phone": phone}, {"$set": {"member_id": member_id}})
- backend/api/main.py:368:    """Create or update the single users_collection record for `phone`.
- backend/api/main.py:381:    user = users_collection.find_one({"phone": phone})
- backend/api/main.py:384:        users_collection.insert_one({
- backend/api/main.py:396:        users_collection.update_one({"phone": phone}, {"$set": {"name": name}})
- backend/api/main.py:516:    user = users_collection.find_one({"phone": phone}) if phone else None
- backend/api/main.py:524:        users_collection.update_one(
- backend/api/main.py:563:            users_collection.insert_one({"phone": phone, "name": None, **enrollment})
- backend/api/main.py:565:            users_collection.update_one({"phone": phone}, {"$set": enrollment})
- backend/api/main.py:620:                users_collection.update_one(
- backend/api/main.py:658:    user = users_collection.find_one({"phone": phone})
- backend/database/mongo.py:46:    users_collection = _InMemoryCollection()
- backend/database/mongo.py:55:        users_collection = db["users"]
- backend/database/mongo.py:60:        users_collection = _InMemoryCollection()
- backend/tests/test_join_verify_gaze_gate.py:39:    m.users_collection.insert_one({
- backend/tests/test_member_ids.py:40:    main.users_collection.update_one(
- backend/tests/test_member_ids.py:63:    record = main.users_collection.find_one({"phone": phone})
- backend/tests/test_member_ids.py:73:    first = main.users_collection.find_one({"phone": phone})["member_id"]
- backend/tests/test_member_ids.py:78:    assert main.users_collection.find_one({"phone": phone})["member_id"] == first
- backend/tests/test_member_ids.py:83:    main.users_collection.insert_one({
- backend/tests/test_member_ids.py:91:    backfilled = main.users_collection.find_one({"phone": phone})["member_id"]
- backend/tests/test_name_locked.py:67:    assert main.users_collection.find_one({"phone": phone})["name"] == "Ada Lovelace"
- backend/tests/test_name_locked.py:74:    main.users_collection.update_one(
- backend/tests/test_name_locked.py:91:    main.users_collection.update_one(
- backend/tests/test_name_locked.py:107:    main.users_collection.insert_one({"phone": phone, "name": None})
- backend/tests/test_name_locked.py:112:    assert main.users_collection.find_one({"phone": phone})["name"] == "Backfilled"
- backend/tests/test_red_revocation.py:39:    """One users_collection record with a known member_id, so a hand-built
- backend/tests/test_red_revocation.py:42:    if main.users_collection.find_one({"phone": phone}) is None:
- backend/tests/test_red_revocation.py:43:        main.users_collection.insert_one({"phone": phone, **fields})
- backend/tests/test_red_revocation.py:45:        main.users_collection.update_one({"phone": phone}, {"$set": fields})
- backend/tests/test_user_name_persistence.py:3:There is exactly ONE users_collection record per phone: /auth/verify-otp
- backend/tests/test_user_name_persistence.py:33:    documents = getattr(main.users_collection, "_documents", None)
- backend/tests/test_user_name_persistence.py:70:    main.users_collection.update_one(
- backend/tests/test_user_name_persistence.py:99:    main.users_collection.update_one(

Contexts (main.py):

#### backend/api/main.py (lines 340-401)
```python
340: def _new_member_id():
341:     """A stable, non-guessable public id for one account.
342: 
343:     12 hex chars. Generated once per user record and never changed: it is the
344:     identity the room protocol and the extension key members by, because
345:     phone_masked (****** + last 4) is a display field two accounts can share.
346:     """
347:     return secrets.token_hex(6)
348: 
349: 
350: def ensure_member_id(user, phone):
351:     """The record's member_id, generated and persisted if it has none.
352: 
353:     Lazy backfill for records created before member ids existed, so an old
354:     account gets one the first time it needs it rather than on a migration.
355:     """
356:     member_id = (user or {}).get("member_id")
357:     if member_id:
358:         return member_id
359: 
360:     member_id = _new_member_id()
361:     users_collection.update_one({"phone": phone}, {"$set": {"member_id": member_id}})
362:     if user is not None:
363:         user["member_id"] = member_id
364:     return member_id
365: 
366: 
367: def _upsert_user(phone, name):
368:     """Create or update the single users_collection record for `phone`.
369: 
370:     There is exactly one record per phone for the whole lifetime of the
371:     account: it is born here at verify-otp time (holding phone, name and
372:     member_id) and later gains face_encoding/baseline/liveness_sessions when
373:     the user enrolls.
374: 
375:     The display name is write-once. It is set from the first OTP that creates
376:     the record and never overwritten, so a later send-otp submitting a
377:     different name cannot rename an enrolled identity that other people in a
378:     call see. Returns the name now stored on the record, which is what the
379:     JWT and every call session carry -- never the newly submitted one.
380:     """
381:     user = users_collection.find_one({"phone": phone})
382: 
383:     if user is None:
384:         users_collection.insert_one({
385:             "phone": phone, "name": name, "member_id": _new_member_id(),
386:         })
387:         return name
388: 
389:     ensure_member_id(user, phone)
390: 
391:     stored_name = user.get("name")
392:     if stored_name:
393:         return stored_name
394: 
395:     if name:
396:         users_collection.update_one({"phone": phone}, {"$set": {"name": name}})
397:         return name
398: 
399:     return stored_name
400: 
401: 
```
(Enrollment averaging step: _mean_encoding at main.py 575-585, called in _do_verify_prompt at 513-570 — printed above in 3b.)

#### backend/database/mongo.py (whole file)
```
1: import os
2: import sys
3: from types import SimpleNamespace
4: 
5: try:
6:     from pymongo import MongoClient
7: except ImportError:
8:     MongoClient = None
9: 
10: 
11: class _InMemoryCollection:
12:     def __init__(self):
13:         self._documents = []
14: 
15:     def find_one(self, query=None):
16:         query = query or {}
17: 
18:         for document in self._documents:
19:             if all(document.get(key) == value for key, value in query.items()):
20:                 return document
21: 
22:         return None
23: 
24:     def insert_one(self, document):
25:         self._documents.append(dict(document))
26:         return SimpleNamespace(inserted_id=len(self._documents))
27: 
28:     def update_one(self, query, update):
29:         document = self.find_one(query)
30: 
31:         if document is None:
32:             return SimpleNamespace(matched_count=0, modified_count=0)
33: 
34:         for field, value in update.get("$set", {}).items():
35:             document[field] = value
36: 
37:         for field, value in update.get("$push", {}).items():
38:             document.setdefault(field, []).append(value)
39: 
40:         return SimpleNamespace(matched_count=1, modified_count=1)
41: 
42: 
43: if MongoClient is None:
44:     print("WARNING: user store backend=in-memory; pymongo is not installed",
45:           file=sys.stderr)
46:     users_collection = _InMemoryCollection()
47:     print("WARNING: user store backend=in-memory (data will NOT persist)")
48: else:
49:     try:
50:         mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
51:         client = MongoClient(mongo_uri,
52:                              serverSelectionTimeoutMS=2000)
53:         client.admin.command("ping")
54:         db = client["deepshield"]
55:         users_collection = db["users"]
56:         print("WARNING: user store backend=mongo")
57:     except Exception:
58:         print("WARNING: user store backend=in-memory; MongoDB is unreachable",
59:               file=sys.stderr)
60:         users_collection = _InMemoryCollection()
61:         print("WARNING: user store backend=in-memory (data will NOT persist)")
```

### 3d. sessions.py

#### backend/sessions.py (lines 186-208)
```python
186: def l2_distance(a, b):
187:     """Simple L2 distance between two equal-length encoding vectors."""
188:     return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
189: 
190: 
191: def check_identity_consistency(session):
192:     """Update session identity flag from max pairwise distance across
193:     all stored monitor_encodings (from ml_signals.compute_encoding)."""
194:     encs = session["monitor_encodings"]
195:     if len(encs) < 2:
196:         return
197: 
198:     max_dist = 0.0
199:     for i in range(len(encs)):
200:         for j in range(i + 1, len(encs)):
201:             dist = l2_distance(encs[i], encs[j])
202:             if dist > max_dist:
203:                 max_dist = dist
204: 
205:     if max_dist > IDENTITY_MAX_DISTANCE:
206:         session["identity_inconsistent"] = True
207: 
208: 
```

#### backend/sessions.py (lines 102-122)
```python
102: def create_session(phone=None, prompt_count=3):
103:     """Create a new enrollment session, returns (session_id, session)."""
104:     evict_expired_sessions()
105:     selected = random.sample(PROMPTS, prompt_count)
106:     session_id = uuid4().hex
107: 
108:     session = {
109:         "phone": phone,
110:         "prompts": selected,
111:         "created": time.time(),
112:         "monitor_encodings": [],
113:         "prompt_results": [],
114:         "reveal_params": [None] * prompt_count,
115:         "last_monitor_ts": None,
116:         "continuity_broken": False,
117:         "identity_inconsistent": False,
118:     }
119:     SESSIONS[session_id] = session
120:     return session_id, session
121: 
122: 
```
monitor_encodings appended at main.py:500 (see 3b, lines 494-501).
backend/sessions.py:112:        "monitor_encodings": [],
backend/sessions.py:193:    all stored monitor_encodings (from ml_signals.compute_encoding)."""
backend/sessions.py:194:    encs = session["monitor_encodings"]
backend/api/main.py:500:            session["monitor_encodings"].append(encodings_this_batch[len(encodings_this_batch) // 2])

### 3e. escalation.py

#### backend/escalation.py (whole file)
```
1: """Escalation state machine for live call monitoring.
2: 
3: Feeds score_frame() results (see ml_signals.py) over time and tracks a
4: green / yellow / red state:
5: 
6:   - score >= HIGH_THRESHOLD                    -> green
7:   - LOW_THRESHOLD <= score < HIGH_THRESHOLD     -> yellow, challenge requested
8:   - score < LOW_THRESHOLD                       -> red
9:   - a failed or absent challenge response from yellow -> red
10:   - a passed challenge response from yellow     -> green
11: 
12: Pure Python, no camera/network involved — fully unit-testable with fake
13: score dicts.
14: """
15: 
16: GREEN = "green"
17: YELLOW = "yellow"
18: RED = "red"
19: 
20: HIGH_THRESHOLD = 0.85
21: LOW_THRESHOLD = 0.60
22: 
23: 
24: class EscalationTracker:
25:     def __init__(self):
26:         self.state = GREEN
27:         self.challenge_pending = False
28:         self.last_challenge_at = None
29: 
30:     def feed_score(self, result):
31:         """Feed one score_frame()-shaped result. Returns the new state.
32: 
33:         Sets self.challenge_pending = True the moment the state transitions
34:         INTO yellow (a challenge should be emitted); it stays pending until
35:         challenge_response() resolves it, or the score drops straight to red.
36:         """
37:         score = result.get("score", 0.0)
38: 
39:         if score >= HIGH_THRESHOLD:
40:             new_state = GREEN
41:         elif score >= LOW_THRESHOLD:
42:             new_state = YELLOW
43:         else:
44:             new_state = RED
45: 
46:         if new_state == YELLOW and self.state != YELLOW:
47:             self.challenge_pending = True
48:         elif new_state == RED:
49:             self.challenge_pending = False
50:         elif new_state == GREEN:
51:             self.challenge_pending = False
52: 
53:         self.state = new_state
54:         return self.state
55: 
56:     def challenge_response(self, passed):
57:         """Resolve a pending (or not) challenge. Returns the new state.
58: 
59:         A passed challenge from yellow returns to green. A failed or
60:         effectively-absent (passed=False) response sends state to red.
61:         Only meaningful from yellow; calling it from green/red is a no-op
62:         for green (nothing pending) but still allowed to force red.
63:         """
64:         if self.state == YELLOW:
65:             if passed:
66:                 self.state = GREEN
67:             else:
68:                 self.state = RED
69:             self.challenge_pending = False
70:         elif not passed:
71:             self.state = RED
72:             self.challenge_pending = False
73: 
74:         return self.state
```

### 3f. Callers of compute_encoding / score_frame

#### backend/api/main.py (lines 484-520)
```python
484: 
485:             frame = _decode_frame(dataurl)
486:             if frame is None:
487:                 monitor_present_flags.append(False)
488:                 continue
489: 
490:             landmarks = cv_engine.extract_landmarks(frame)
491:             monitor_present_flags.append(landmarks is not None)
492: 
493:             if landmarks is not None:
494:                 encodings_this_batch.append(ml_signals.compute_encoding(frame))
495: 
496:         sessions.check_monitor_continuity(session, monitor_ts, monitor_present_flags)
497: 
498:         if encodings_this_batch:
499:             # one representative encoding per verify-prompt call, like before
500:             session["monitor_encodings"].append(encodings_this_batch[len(encodings_this_batch) // 2])
501:             sessions.check_identity_consistency(session)
502: 
503:     # ── Liveness validation via cv_engine (real, Section 2) ─────────────────
504:     liveness_ok = cv_engine.validate_prompt(prompt, landmarks_sequence, ts_sequence)
505: 
506:     reaction_ms = _compute_reaction_ms(prompt, landmarks_sequence, ts_sequence, reveal_shown_at)
507: 
508:     if not liveness_ok:
509:         sessions.record_prompt_result(session, prompt, False, reaction_ms)
510:         return _finalize_response(False, f"Liveness failed for prompt: {prompt}", session, prompt_index, phone)
511: 
512:     # ── Face-match via the ML stub ──────────────────────────────────────────
513:     encodings = [ml_signals.compute_encoding(f) for f in candidate_frames]
514:     mean_enc = _mean_encoding(encodings)
515: 
516:     user = users_collection.find_one({"phone": phone}) if phone else None
517: 
518:     if user and user.get("face_encoding"):
519:         stored = user["face_encoding"]
520:         distance = sessions.l2_distance(stored, mean_enc)
```

#### backend/api/main.py (lines 1198-1220)
```python
1198:                     "state": new_state,
1199:                     "score": None,
1200:                     "signals": None,
1201:                 })
1202:                 continue
1203: 
1204:             mtype = msg.get("type")
1205: 
1206:             if mtype == "frame":
1207:                 frame = _decode_frame(msg.get("frame", ""))
1208:                 result = ml_signals.score_frame(frame, baseline=None)
1209:                 if _debug_metrics_enabled() and isinstance(msg.get("debug_score"), (int, float)):
1210:                     result = {**result, "score": float(msg["debug_score"])}
1211:                 state = tracker.feed_score(result)
1212:                 call_session["last_score"] = result.get("score")
1213: 
1214:                 if state == escalation.RED:
1215:                     await _revoke_call_session(
1216:                         call_session, websocket,
1217:                         result.get("score"), result.get("signals"),
1218:                     )
1219:                     return
1220: 
```

#### backend/tests/test_challenge_response_trust.py — matches of `score_frame` (±10 lines)
```python
55:     monkeypatch.setenv("DEBUG_METRICS", "0")
56:     token = _call_token()
57: 
58:     websocket = client.websocket_connect(f"/call/monitor?token={token}")
59:     websocket.__enter__()
60:     try:
61:         # debug_score is gated too, so drive to yellow with a real score by
62:         # patching the scorer rather than asking the server to trust us.
63:         assert websocket.receive_json()["state"] == "green"
64:         monkeypatch.setattr(
65:             main.ml_signals, "score_frame",
66:             lambda frame, baseline=None: {"score": 0.7, "signals": None},
67:         )
68:         websocket.send_json({"type": "frame", "frame": ""})
69:         assert websocket.receive_json()["state"] == "yellow"
70:         assert websocket.receive_json()["type"] == "challenge"
71: 
72:         # The lie: passed=true with nothing to back it up.
73:         websocket.send_json({"type": "challenge_response", "passed": True})
74: 
75:         assert websocket.receive_json()["state"] == "red"
: -
87: 
88: def test_empty_frames_fail_when_the_debug_gate_is_off(client, monkeypatch):
89:     monkeypatch.setenv("DEBUG_METRICS", "0")
90:     token = _call_token()
91: 
92:     websocket = client.websocket_connect(f"/call/monitor?token={token}")
93:     websocket.__enter__()
94:     try:
95:         assert websocket.receive_json()["state"] == "green"
96:         monkeypatch.setattr(
97:             main.ml_signals, "score_frame",
98:             lambda frame, baseline=None: {"score": 0.7, "signals": None},
99:         )
100:         websocket.send_json({"type": "frame", "frame": ""})
101:         assert websocket.receive_json()["state"] == "yellow"
102:         assert websocket.receive_json()["type"] == "challenge"
103: 
104:         websocket.send_json({"type": "challenge_response", "frames": []})
105: 
106:         assert websocket.receive_json()["state"] == "red"
107:         with pytest.raises(WebSocketDisconnect) as exc_info:
```

#### backend/tests/test_ws_protocol_doc.py — matches of `score_frame` (±10 lines)
```python
53:         in_code.update(int(n) for n in re.findall(r"4\d{3}", call))
54: 
55:     text = _doc_text()
56:     in_doc = {int(n) for n in re.findall(r"^\| (4\d{3}) \|", text, re.MULTILINE)}
57: 
58:     assert in_code == {4401, 4403, 4409}, in_code
59:     assert in_code == in_doc, f"code={in_code} doc={in_doc}"
60: 
61: 
62: def test_documented_signals_keys_match_the_stub():
63:     signals = ml_signals.score_frame(None)["signals"]
64: 
65:     assert set(signals) == {"face_match", "genconvit", "geometry"}
66:     text = _doc_text()
67:     for key in signals:
68:         assert f"| `{key}` | number | 0..1 |" in text
69:     assert "PLACEHOLDER" in text
70: 
71: 
72: def test_every_prompt_key_is_documented_with_its_duration():
73:     text = _doc_text()
```

### 3g. DEBUG_METRICS

#### backend/api/main.py (lines 232-324)
```python
232: 
233: 
234: # ── Calibration logging (Section 2) ─────────────────────────────────────────
235: # Purely diagnostic: never affects validation behavior (cv_engine.validate_prompt
236: # is called separately and its result is what actually decides ok/liveness_ok).
237: # Default on in development so thresholds can be tuned against real cameras;
238: # DEBUG_METRICS=1/0 overrides explicitly in any environment.
239: def _debug_metrics_enabled():
240:     env_val = os.getenv("DEBUG_METRICS")
241:     if env_val is not None:
242:         return env_val == "1"
243:     return os.getenv("APP_ENV", "development") == "development"
244: 
245: 
246: def _log_debug_metrics(prompt, landmarks_sequence, ts_sequence):
247:     """Log a compact per-frame metrics table plus a min/max/mean summary
248:     and the threshold entry for `prompt`, so raw signal values can be
249:     compared against THRESHOLDS while calibrating."""
250:     if not landmarks_sequence:
251:         return
252: 
253:     ears, smiles, yaws, pitches, eb_raises, m_opens, gaze_xs, gaze_ys = ([] for _ in range(8))
254: 
255:     print(f"{'idx':>4} {'ts':>10} {'EAR':>8} {'smile':>8} {'yaw':>8} {'pitch':>8} "
256:           f"{'ebRaise':>8} {'mOpen':>8} {'gazeX':>8} {'gazeY':>8}")
257: 
258:     for i, lm in enumerate(landmarks_sequence):
259:         ear, smile, yaw, pitch = getEAR(lm), getSmileRatio(lm), getYaw(lm), getPitch(lm)
260:         eb, mo = getEyebrowRaise(lm), getMouthOpening(lm)
261:         gx, gy = cv_engine.estimate_gaze(lm)
262: 
263:         ears.append(ear); smiles.append(smile); yaws.append(yaw); pitches.append(pitch)
264:         eb_raises.append(eb); m_opens.append(mo); gaze_xs.append(gx); gaze_ys.append(gy)
265: 
266:         ts_val = ts_sequence[i] if i < len(ts_sequence) else i * 150
267:         print(f"{i:>4} {ts_val:>10.0f} {ear:>8.4f} {smile:>8.4f} {yaw:>8.4f} {pitch:>8.4f} "
268:               f"{eb:>8.4f} {mo:>8.4f} {gx:>8.4f} {gy:>8.4f}")
269: 
270:     def _stats(arr):
271:         return f"min={min(arr):.4f} max={max(arr):.4f} mean={sum(arr) / len(arr):.4f}"
272: 
273:     print(f"SUMMARY [{prompt}] EAR({_stats(ears)}) smile({_stats(smiles)}) "
274:           f"yaw({_stats(yaws)}) pitch({_stats(pitches)}) ebRaise({_stats(eb_raises)}) "
275:           f"mOpen({_stats(m_opens)}) gazeX({_stats(gaze_xs)}) gazeY({_stats(gaze_ys)})")
276:     print(f"THRESHOLDS[{prompt}] = {THRESHOLDS.get(prompt, 'N/A')}")
277: 
278: 
279: # Read the real default straight off check_gaze_at_target's signature rather
280: # than hardcoding it here, so this diagnostic can never drift from the
281: # actual tolerance cv_engine uses to decide pass/fail.
282: _GAZE_TOLERANCE_DEFAULT = inspect.signature(cv_engine.check_gaze_at_target).parameters["tolerance"].default
283: 
284: 
285: def _log_gaze_debug_metrics(index, num_frames, decoded_count, landmarks_sequence, target_x, target_y, detail):
286:     """Diagnostic-only (gated on DEBUG_METRICS): never affects the pass/fail
287:     decision — `detail` is the exact dict cv_engine.gaze_check_detail()
288:     already produced for this call, so nothing here is recomputed and
289:     nothing can drift out of sync with the actual decision. Logs, per
290:     submitted frame, whether it decoded and the landmark count found
291:     (that part happens in the caller's loop), then one summary line with
292:     the computed baseline, dx/dy (peak baseline-relative displacement —
293:     the real calibration signal, since GAZE_MOVEMENT_MIN_X/_Y, not
294:     `tolerance`, is what dx/dy get compared against on required axes) and
295:     both per-axis mins, so a rejected gaze attempt can be diagnosed
296:     instantly as decode failure / no-face / no-iris / genuinely off-gaze.
297:     """
298:     faces = len(landmarks_sequence)
299:     iris_frames = sum(1 for lm in landmarks_sequence if lm is not None and len(lm) >= 478)
300:     passed = detail["passed"]
301:     mins = f"GAZE_MOVEMENT_MIN_X={cv_engine.GAZE_MOVEMENT_MIN_X} GAZE_MOVEMENT_MIN_Y={cv_engine.GAZE_MOVEMENT_MIN_Y}"
302: 
303:     if detail["baseline"] is not None:
304:         baseline_x, baseline_y = detail["baseline"]
305:         dx, dy = detail["dx"], detail["dy"]
306:         dx_str = f"{dx:.4f}" if dx is not None else "N/A"
307:         dy_str = f"{dy:.4f}" if dy is not None else "N/A"
308:         print(f"GAZE[{index}] baseline=({baseline_x:.4f},{baseline_y:.4f}) "
309:               f"target=({target_x:.4f},{target_y:.4f}) dx={dx_str} dy={dy_str} "
310:               f"{mins} tolerance={_GAZE_TOLERANCE_DEFAULT} "
311:               f"x_required={detail['x_required']} y_required={detail['y_required']} reason={detail['reason']}")
312:     else:
313:         print(f"GAZE[{index}] baseline=N/A (no landmarked frames) "
314:               f"target=({target_x:.4f},{target_y:.4f}) {mins} "
315:               f"tolerance={_GAZE_TOLERANCE_DEFAULT} reason={detail['reason']}")
316: 
317:     print(f"GAZE index={index} frames={num_frames} decoded={decoded_count} faces={faces} "
318:           f"iris={iris_frames} target=({target_x:.4f},{target_y:.4f}) result={'PASS' if passed else 'FAIL'}")
319: 
320: 
321: # ════════════════════════════════════════════════════════════════════════════
322: # Internal orchestration for the /auth, /enroll, and /call routes.
323: # ════════════════════════════════════════════════════════════════════════════
324: 
```

#### backend/api/main.py (lines 466-476)
```python
466:             candidate_frames.append(frame)
467:             ts_sequence.append(ts)
468: 
469:     if len(landmarks_sequence) == 0:
470:         return {"ok": False, "detail": "No face landmarks detected"}
471: 
472:     if _debug_metrics_enabled():
473:         _log_debug_metrics(prompt, landmarks_sequence, ts_sequence)
474: 
475:     # ── Monitor-frame continuity + identity checks ─────────────────────────
476:     if monitor_frames:
```

#### backend/api/main.py (lines 700-710)
```python
700: 
701: 
702: def _do_gaze_verify(session_id, index, frames, timestamps, phone):
703:     """Runs `def` (threadpool) — decodes frames and runs the real gaze CV
704:     (cv_engine.estimate_gaze / check_gaze_at_target), never `async def`."""
705:     debug = _debug_metrics_enabled()
706:     session = sessions.SESSIONS.get(session_id)
707: 
708:     if not sessions.is_gaze_session(session) or sessions.is_expired(session):
709:         if debug:
710:             print(f"GAZE index={index} frames={len(frames)} decoded=0 faces=0 iris=0 "
```

#### backend/api/main.py (lines 760-772)
```python
760:                 gx, gy = cv_engine.estimate_gaze(landmarks)
761:                 print(f"GAZE[{index}] frame={i} decoded=True dims=({h}x{w}) "
762:                       f"landmarks={len(landmarks)} gaze=({gx:.4f},{gy:.4f})")
763: 
764:     gaze_detail = cv_engine.gaze_check_detail(landmarks_sequence, target_x, target_y)
765:     passed = gaze_detail["passed"]
766: 
767:     if debug:
768:         _log_gaze_debug_metrics(index, len(frames), decoded_count, landmarks_sequence,
769:                                  target_x, target_y, gaze_detail)
770: 
771:     sessions.record_gaze_result(session, index, passed)
772: 
```

#### backend/api/main.py (lines 1205-1215)
```python
1205: 
1206:             if mtype == "frame":
1207:                 frame = _decode_frame(msg.get("frame", ""))
1208:                 result = ml_signals.score_frame(frame, baseline=None)
1209:                 if _debug_metrics_enabled() and isinstance(msg.get("debug_score"), (int, float)):
1210:                     result = {**result, "score": float(msg["debug_score"])}
1211:                 state = tracker.feed_score(result)
1212:                 call_session["last_score"] = result.get("score")
1213: 
1214:                 if state == escalation.RED:
1215:                     await _revoke_call_session(
```

#### backend/api/main.py (lines 1250-1260)
```python
1250:                 # A client NEVER decides whether it passed its own liveness
1251:                 # challenge. `passed` is honoured only behind the same debug
1252:                 # gate as debug_score; in any other configuration the field is
1253:                 # ignored outright and the frames are what decide.
1254:                 if asserted is not None and _debug_metrics_enabled():
1255:                     logger.warning("challenge_response.passed honoured (debug)")
1256:                     passed = bool(asserted)
1257:                 else:
1258:                     # Evaluate the supplied frames against the active challenge
1259:                     # via cv_engine (real, Section 2). No frames, no pass.
1260:                     response_frames = msg.get("frames") or []
```

#### backend/validators/thresholds.py — matches of `DEBUG_METRICS` (±10 lines)
```python
1: # ── Shared tunable constants (calibrate these against real cameras via
2: # DEBUG_METRICS, not the per-action THRESHOLDS entries below) ──────────────
3: 
4: # How many leading frames of a captured sequence establish the "neutral"
5: # baseline for ratio-based checks (smile) that compare against a per-user
6: # resting expression instead of a flat absolute threshold.
7: NEUTRAL_BASELINE_FRAMES = 3
8: 
9: # Minimum increase in the face-width-normalized mouth-width ratio (see
10: # landmarkUtils.getSmileRatio) over the neutral baseline required to count
11: # as "smiling". Deliberately width-based, not the height/width "MAR" — MAR
12: # alone can't tell a smile from simply opening the mouth.
```
Logging to backend/logs/: NOT FOUND: backend/logs directory does not exist; grep for 'logs' in backend .py returned nothing.

### 3h. tests/test_cv_engine.py skipped test

#### backend/tests/test_cv_engine.py (lines 80-99)
```python
80: @pytest.mark.skipif(
81:     not os.path.exists(os.path.join(os.path.dirname(__file__), "fixtures", "face.jpg")),
82:     reason=(
83:         "No real face image is bundled in this repo (checked: no detectable "
84:         "face in frontend/src/assets/hero.png). The extract_landmarks() "
85:         "conversion logic itself is already covered deterministically by "
86:         "the synthetic-shape tests above. Drop a real face photo at "
87:         "tests/fixtures/face.jpg to exercise the actual MediaPipe model "
88:         "end to end and un-skip this test."
89:     ),
90: )
91: def test_extract_landmarks_real_face_image():
92:     import cv2
93: 
94:     fixture_path = os.path.join(os.path.dirname(__file__), "fixtures", "face.jpg")
95:     frame = cv2.imread(fixture_path)
96:     landmarks = cv_engine.extract_landmarks(frame)
97:     assert landmarks is not None
98:     assert len(landmarks) == 478
99: 
```

### 3i. docs/ws-protocol.md section 6
```markdown
244: ## 6. `signals` schema
245: 
246: ```json
247: {"face_match": 0.96, "genconvit": 0.94, "geometry": 0.93}
248: ```
249: 
250: | Key | Type | Range | Meaning |
251: |---|---|---|---|
252: | `face_match` | number | 0..1 | Similarity to the enrolled face encoding. Higher is more likely the enrolled person. |
253: | `genconvit` | number | 0..1 | GenConViT deepfake-detection confidence. Higher is more likely genuine. |
254: | `geometry` | number | 0..1 | Facial-geometry plausibility. Higher is more likely a real 3D face. |
255: 
256: **PLACEHOLDER.** `ml_signals.score_frame()` is a stub: it ignores the frame and returns constant `score: 0.95` with constant signals `{face_match: 0.96, genconvit: 0.94, geometry: 0.93}`. Keys and ranges above are the contract and will not change; the values are not real until `ml_signals` is implemented. Until then, `debug_score` is the only way to drive the state machine.
257: 
258: ---
259: 
```

#### backend/tests/test_ws_protocol_doc.py (whole file)
```
1: """docs/ws-protocol.md is the extension's contract — keep it true.
2: 
3: These are not documentation-style tests: each one pins a constant or a wire
4: field that the doc states verbatim, so a backend change that silently breaks
5: the published contract fails here.
6: """
7: import re
8: from pathlib import Path
9: 
10: import api.main as main
11: import escalation
12: import ml_signals
13: import rooms
14: import sessions
15: 
16: DOC = Path(__file__).resolve().parents[2] / "docs" / "ws-protocol.md"
17: 
18: 
19: def _doc_text():
20:     return DOC.read_text(encoding="utf-8")
21: 
22: 
23: def test_doc_exists():
24:     assert DOC.is_file()
25: 
26: 
27: def test_documented_constants_match_the_code():
28:     text = _doc_text()
29: 
30:     assert escalation.HIGH_THRESHOLD == 0.85
31:     assert escalation.LOW_THRESHOLD == 0.60
32:     assert main.CALL_TOKEN_TTL_SECONDS == 3600
33:     assert sessions.SESSION_TIMEOUT_SECONDS == 600
34:     assert rooms.ROOM_ID_LENGTH == 6
35: 
36:     assert "| `HIGH_THRESHOLD` | 0.85 |" in text
37:     assert "| `LOW_THRESHOLD` | 0.60 |" in text
38:     assert "| `CALL_TOKEN_TTL_SECONDS` | 3600 |" in text
39:     assert rooms.ROOM_ID_ALPHABET in text
40: 
41: 
42: def test_documented_close_codes_are_the_ones_the_code_sends():
43:     """The set of app-defined close codes in the code == the set in the doc.
44: 
45:     Matched by value rather than by source text, so a `close(code=X if ... else
46:     Y)` still counts -- but a NEW code added to either side without the other
47:     fails here.
48:     """
49:     source = Path(main.__file__).read_text(encoding="utf-8")
50: 
51:     in_code = set()
52:     for call in re.findall(r"websocket\.close\(code=([^)]*)\)", source):
53:         in_code.update(int(n) for n in re.findall(r"4\d{3}", call))
54: 
55:     text = _doc_text()
56:     in_doc = {int(n) for n in re.findall(r"^\| (4\d{3}) \|", text, re.MULTILINE)}
57: 
58:     assert in_code == {4401, 4403, 4409}, in_code
59:     assert in_code == in_doc, f"code={in_code} doc={in_doc}"
60: 
61: 
62: def test_documented_signals_keys_match_the_stub():
63:     signals = ml_signals.score_frame(None)["signals"]
64: 
65:     assert set(signals) == {"face_match", "genconvit", "geometry"}
66:     text = _doc_text()
67:     for key in signals:
68:         assert f"| `{key}` | number | 0..1 |" in text
69:     assert "PLACEHOLDER" in text
70: 
71: 
72: def test_every_prompt_key_is_documented_with_its_duration():
73:     text = _doc_text()
74: 
75:     for prompt in sessions.PROMPTS:
76:         assert f"`{prompt}`" in text, f"{prompt} missing from the prompt table"
77: 
78:     # The five prompts with a non-default duration are listed individually.
79:     for prompt in sorted(sessions.TIME_BASED_PROMPTS):
80:         duration = main.challenge_duration_seconds(prompt)
81:         assert f"| `{prompt}` | {duration} |" in text
82: 
83: 
84: def test_every_route_in_the_app_is_documented():
85:     text = _doc_text()
86:     undocumented = []
87: 
88:     for route in main.app.routes:
89:         path = getattr(route, "path", "")
90:         if not path.startswith(("/auth", "/enroll", "/call")):
91:             continue
92:         if f"`{path}" not in text:
93:             undocumented.append(path)
94: 
95:     assert not undocumented, f"routes missing from docs/ws-protocol.md: {undocumented}"
96: 
97: 
98: def test_documented_message_types_are_the_ones_implemented():
99:     text = _doc_text()
100: 
101:     for message_type in ("status", "challenge", "error", "room_snapshot", "member_update"):
102:         assert re.search(rf"^### `{message_type}`$", text, re.MULTILINE), message_type
103: 
104:     for message_type in ("frame", "challenge_response"):
105:         assert re.search(rf"^### `{message_type}`$", text, re.MULTILINE), message_type
106: 
107: 
108: def test_every_field_the_server_puts_in_a_challenge_is_documented():
109:     """A field added to challenge_message() without a doc row fails here."""
110:     text = _doc_text()
111: 
112:     for field in main.challenge_message("blink_smile"):
113:         if field == "type":
114:             continue
115:         assert f"| `{field}` |" in text, f"challenge.{field} is not documented"
116: 
117:     # remaining_seconds is the one clients must count down from.
118:     assert "| `remaining_seconds` | number |" in text
119:     assert "**What to count down from.**" in text
120: 
121: 
122: def test_doc_records_that_passed_is_debug_gated():
123:     """The client-asserted challenge result is debug-only; §3 must say so in
124:     the same terms as debug_score, or an extension author will trust it."""
125:     text = _doc_text()
126: 
127:     gate = "`DEBUG_METRICS=1`, or when `DEBUG_METRICS` is unset and `APP_ENV=development`"
128:     # Stated for BOTH the frame debug_score and the challenge_response passed.
129:     assert text.count(gate) >= 2
130:     assert "the same gate as `debug_score`" in text
131:     assert "the result is server-decided" in text
132: 
133: 
134: def test_doc_records_the_signalling_relay_fields():
135:     text = _doc_text()
136: 
137:     assert "| `from` | string | **server** |" in text
138:     assert "| `to` | string | client |" in text
139:     # Grouped by room, not by token — the whole point of the rewrite.
140:     assert "not by call token" in text
```

### 3j. .gitignore

#### .gitignore (whole file)
```
1: # Python
2: __pycache__/
3: *.py[cod]
4: *.pyo
5: *.pyd
6: *.so
7: *.egg
8: *.egg-info/
9: dist/
10: build/
11: .eggs/
12: venv/
13: .venv/
14: env/
15: .env
16: !.env.example
17: 
18: # Node
19: node_modules/
20: dist/
21: .cache/
22: .parcel-cache/
23: *.tsbuildinfo
24: .env.local
25: .env.development.local
26: .env.test.local
27: .env.production.local
28: !.env.example
29: 
30: # ML Models (large binary files — store in cloud storage)
31: *.pth
32: *.pt
33: *.onnx
34: *.h5
35: *.pkl
36: ml/models/*.pth
37: ml/models/*.pt
38: 
39: # Datasets
40: data/
41: datasets/
42: 
43: # IDE
44: .vscode/
45: .idea/
46: *.swp
47: *.swo
48: .DS_Store
49: Thumbs.db
50: 
51: # Logs
52: *.log
53: logs/
54: 
55: # Test coverage
56: .coverage
57: htmlcov/
58: .pytest_cache/
59: coverage/
60: 
61: # OS
62: .DS_Store
63: *.DS_Store
```
backend/.gitignore: NOT FOUND (no such file)

### 3k. backend/tests listing
```
total 152
drwxr-xr-x 1 nehal 197609    0 Sep 18 13:38 .
drwxr-xr-x 1 nehal 197609    0 Sep 18 12:24 ..
drwxr-xr-x 1 nehal 197609    0 Sep 18 13:42 __pycache__
-rw-r--r-- 1 nehal 197609 2469 Sep 18 11:16 test_auth_jwt.py
-rw-r--r-- 1 nehal 197609 5587 Sep 18 12:29 test_call_me_and_leave.py
-rw-r--r-- 1 nehal 197609 5330 Sep 18 13:34 test_challenge_response_trust.py
-rw-r--r-- 1 nehal 197609 5522 Sep 18 13:40 test_challenge_timing.py
-rw-r--r-- 1 nehal 197609 9761 Sep 18 11:16 test_cv_engine.py
-rw-r--r-- 1 nehal 197609 2501 Aug 14 18:58 test_escalation.py
-rw-r--r-- 1 nehal 197609 9156 Sep 18 11:13 test_gaze.py
-rw-r--r-- 1 nehal 197609 5629 Sep 18 12:01 test_join_verify_gaze_gate.py
-rw-r--r-- 1 nehal 197609 5066 Sep 18 12:27 test_member_ids.py
-rw-r--r-- 1 nehal 197609 3463 Sep 18 13:40 test_monitor_reconnect.py
-rw-r--r-- 1 nehal 197609 4963 Sep 18 12:26 test_monitor_ws.py
-rw-r--r-- 1 nehal 197609 3798 Sep 18 12:30 test_name_locked.py
-rw-r--r-- 1 nehal 197609 1701 Sep 18 11:19 test_otp.py
-rw-r--r-- 1 nehal 197609 5362 Sep 18 12:26 test_red_revocation.py
-rw-r--r-- 1 nehal 197609 2460 Sep 18 12:26 test_room_routes.py
-rw-r--r-- 1 nehal 197609 2918 Sep 18 12:26 test_rooms.py
-rw-r--r-- 1 nehal 197609 2397 Sep 18 11:18 test_session_ownership.py
-rw-r--r-- 1 nehal 197609 4068 Sep 18 11:21 test_sessions.py
-rw-r--r-- 1 nehal 197609 6712 Sep 18 13:35 test_signal_relay.py
-rw-r--r-- 1 nehal 197609 3544 Sep 18 12:01 test_user_name_persistence.py
-rw-r--r-- 1 nehal 197609 4773 Sep 18 13:42 test_ws_protocol_doc.py

fixtures dir:
ls: cannot access 'backend/tests/fixtures': No such file or directory
```

## Section 4 — Install attempt (venv only)
```
﻿$ pip install dlib-bin
Collecting dlib-bin
  Downloading dlib_bin-20.0.1.post1-cp310-cp310-win_amd64.whl.metadata (1.3 kB)
Downloading dlib_bin-20.0.1.post1-cp310-cp310-win_amd64.whl (2.8 MB)
   ---------------------------------------- 2.8/2.8 MB 2.7 MB/s  0:00:01
Installing collected packages: dlib-bin
Successfully installed dlib-bin-20.0.1.post1

[notice] A new release of pip is available: 26.2.1 -> 26.3
[notice] To update, run: python.exe -m pip install --upgrade pip
(exit 0)

$ pip install face_recognition --no-deps
Requirement already satisfied: face_recognition in .\.venv\lib\site-packages (1.3.0)

[notice] A new release of pip is available: 26.2.1 -> 26.3
[notice] To update, run: python.exe -m pip install --upgrade pip
(exit 0)

$ pip install face_recognition_models pillow
Requirement already satisfied: face_recognition_models in .\.venv\lib\site-packages (0.3.0)
Requirement already satisfied: pillow in .\.venv\lib\site-packages (10.3.0)

[notice] A new release of pip is available: 26.2.1 -> 26.3
[notice] To update, run: python.exe -m pip install --upgrade pip
(exit 0)

$ python -c "import dlib, face_recognition; print('dlib', dlib.__version__, 'OK')"
dlib 20.0.1 OK
(exit 0)

```
