# Plan: Eigene Home-Assistant-Integration für Mistral AI

- **Version:** 1.19 (Externe Review-Befunde)
- **Stand:** 2027-01-02
- **Status:** Alle Phasen 0–6 abgeschlossen. Phasen 0–5 umgesetzt und gemergt (PR #1 Client, PR #3 Config Flow, PR #4 Subentry-Flows, PR #5 Entities, PR #6 Komfort), jede Code-Phase mit zwei unabhängigen Reviews (GLM 5.3 und Mistral Large 4, je Reasoning Effort „high“) und eingearbeiteten Findings – siehe Changelog in Abschnitt 10. Release 0.2.0 vorbereitet (PR #7: Version-Bump, Mindest-HA-Version, Release-Notes, README-Status).
- **Auftraggeber/Entscheider:** Michael (Produktentscheidungen sind verbindlich, siehe Abschnitt 3)
- **Zweck dieses Dokuments:** Vollständiger, selbstkonstanter Plan inkl. Quellen, damit ein reviewender Agent das Konzept prüfen kann, ohne den bisherigen Chat-Verlauf zu kennen.

---

## 1. Ziel und Scope

Eine **neue, eigene Custom Integration** für Home Assistant entwickeln, die Mistral AI über die offizielle Mistral-API anbindet. Die Integration soll:

1. **Conversation Agents** (Assist), **AI Tasks**, **TTS** und **STT** unterstützen – jeweils mit **unabhängigen Konfigurationen** pro Instanz (z. B. mehrere Conversation-Agents mit unterschiedlichen Modellen/Prompts, mehrere TTS-Stimmen).
2. Nach Möglichkeit **vollständig die Home-Assistant Quality Scale** erfüllen (https://contributors.home-assistant.io/core/quality-scale/rules/) – als interne Selbstverpflichtung und Checkliste (Rahmen siehe Abschnitt 6).
3. **Modellabhängige Optionen sauber abbilden** (z. B. `reasoning_effort` statt/wie `temperature`, je nach Modell) – ohne Wartungsaufwand pro Modell und ohne schlechte UX.

**Explizit nicht Ziel:** bestehende Integrationen zu forken oder zu migrieren. Es besteht keine Verbindung zur bestehenden Community-Integration SnarfNL/HA_MistralAI; diese diente nur als Negativbeispiel der Struktur (siehe 4).

---

## 2. Quellen

### 2.1 Home-Assistant-Dokumentation (gelesen)

| Quelle | Entnommene Erkenntnisse |
|---|---|
| https://contributors.home-assistant.io/core/integrations/ | Übersicht Integration-Build; Verweis auf Quality Scale, Tutorial, Lib-Build |
| https://contributors.home-assistant.io/core/integrations/subentries/ | Config Subentries: `ConfigSubentryFlow`, `async_get_supported_subentry_types`, `entry.get_subentries_of_type()`, Entities mit `config_subentry_id`, `reconfigure`-Schritt mit `async_update_reload_and_abort`, `strings.json` unter `config_subentries` mit `entry_type`/`initiate_flow`. Subentries existieren seit HA 2025.1; der Reconfigure-Schritt setzt eine neuere Core-Version voraus |
| https://developers.home-assistant.io/docs/config_entries_index | Config Entry Anatomy: `data`, `options`, `subentries`, `runtime_data` (statt `hass.data`), `async_forward_entry_setups` |
| https://contributors.home-assistant.io/core/entities/conversation/ | `ConversationEntity`: `_async_handle_message(user_input, chat_log)`, `supported_languages` (Property, `"*"` = MATCH_ALL), `supports_streaming`, `ConversationEntityFeature` (Enum: nur `CONTROL`, `AUDIO_INPUT`, `AUDIO_OUTPUT` – **kein** Attachment-Flag; Attachments laufen über `ConversationInput`/`ChatLog`), ChatLog-API (`async_provide_llm_data`, `async_add_delta_content_stream` inkl. `thinking_content`, `async_add_assistant_content`, `async_get_result_from_chat_log`) |
| https://contributors.home-assistant.io/core/entities/ai-task/ | `AITaskEntity`: `AITaskEntityFeature` (`GENERATE_DATA` → `_async_generate_data`, `GENERATE_IMAGE`, `EVALUATE`); Struktur via Selektoren → JSON Schema |
| https://contributors.home-assistant.io/core/entities/tts/ | `TextToSpeechEntity`: `supported_languages`, `async_get_supported_voices(language)`, `async_get_tts_audio(message, language, options)` → `(format, bytes)` |
| https://contributors.home-assistant.io/core/entities/stt/ | `SpeechToTextEntity`: sechs abstrakte `supported_*`-Properties (languages, formats, codecs, bit_rates, sample_rates, channels), `async_process_audio_stream(metadata, stream)` → `SpeechResult`, optional `async_process_audio_stream_with_progress` |
| https://contributors.home-assistant.io/core/quality-scale/ und .../rules/ | 54 Regeln: 20 Bronze, 10 Silver, 21 Gold, 3 Platinum; `quality_scale.yaml` mit `done`/`todo`/`exempt` + Begründung; Tiers sind **kumulativ** (ein Tier erfordert alle Regeln des Tiers und der darunterliegenden) |
| https://contributors.home-assistant.io/core/quality-scale/strict-typing/ | Platinum-Regel: strict typing, typisierter Config Entry überall, Library muss `py.typed` (PEP 561) shippen; „no exceptions“. Core nutzt mypy; dieses Projekt realisiert strict typing mit **Pyright strict** (Tooling analog zum Referenz-Repo `vi_climate_devices`, siehe `pyproject.toml`) |

### 2.2 Mistral-API-Dokumentation (gelesen)

| Quelle | Entnommene Erkenntnisse |
|---|---|
| https://docs.mistral.ai/api/endpoint/chat | `POST /v1/chat/completions`: model, messages, tools, `stream` (SSE, `[DONE]`-Terminator), `temperature`, `max_tokens`, `response_format` (JSON Schema), `reasoning_effort` |
| https://docs.mistral.ai/api/endpoint/audio/transcriptions | `POST /v1/audio/transcriptions` (multipart): model, file, `language`, `diarize` (**erfordert `timestamp_granularities=segment`**), `timestamp_granularities` (segment/word); Streaming-Variante via SSE existiert. Die Integration nutzt seit v1.18 nur model/file/`language` (Diarization nicht exponiert) |
| https://docs.mistral.ai/api/endpoint/audio/speech | `POST /v1/audio/speech`: model, `input`, **`voice_id` XOR `ref_audio` (Pflicht, mutual exclusive)**, `response_format` (mp3/wav/pcm/flac/opus), `instruction`, `language`; Response: JSON mit `audio_data` (base64) |
| https://docs.mistral.ai/api/endpoint/agents | `POST /v1/agents/completions` (agent_id, messages, stream); Conversations-API mit serverseitiger History existiert, ist aber für HA ungeeignet (HA führt den ChatLog client-seitig) |
| https://docs.mistral.ai/api/endpoint/audio (Voices) | `GET /v2/audio/voices` (page_token-cursor-paginiert, `data` + `next_page_token`; Struktur in v1.13 verifiziert, offener Punkt 8.3 erledigt) |
| https://docs.mistral.ai/inference/conversations/reasoning | `reasoning_effort`-Parameter; modellabhängige Wertelisten; Thinking-Chunks in Responses |
| https://docs.mistral.ai/models/overview sowie Modellkarten | Modellliste, Features je Modell. Die Doku-Seiten selbst sind **nicht** maschinenlesbar („Feature availability and parameter limits depend on the model“) – die maschinenlesbare Capability-Quelle ist stattdessen `GET /v1/models` (siehe 2.3), genau das nutzt das Konzept |

### 2.3 Verifizierte Primärdaten (eigene API-Abfrage, in beiden Reviews programmatisch gegengeprüft)

`GET https://api.mistral.ai/v1/models` wurde mit einem echten API-Key abgefragt. Die vollständige Antwort (71 Modelle) liegt als **`mistral_models.json`** in diesem Ordner (enthält keinen Key). Verifiziert und in v1.1 **korrigiert**:

- Alle 71 Einträge haben ein `capabilities`-Objekt mit **allen 15 Sub-Keys** und einen einheitlichen Top-Level-Key-Satz (19 Felder, siehe Anhang A).
- **Konsistenz (korrigierte Fassung):** `audio_speech: true` ⟺ `audio_speech_capabilities` gefüllt. Für Transkription gilt die Kopplung **nicht** als Biconditional: Die 6 Realtime-Modelle (`voxtral-*-realtime-*`) haben `audio_transcription_capabilities` gefüllt, aber `audio_transcription: false` (nur `audio_transcription_realtime: true`). **Filterregel: strikt über die Boolean-Flags filtern, Capabilities-Objekte nur für Optionen nutzen.**
- `reasoning: true` ⟺ `reasoning_efforts` gesetzt; alle Chat-Modelle haben `default_model_temperature` (Werte in den Daten: **0.0, 0.2, 0.3, 1.0**, `null` nur bei Embed-/Moderations-Modellen).
- **Modellverteilung (korrigiert, nicht disjunkt gezählt):** 41 Modelle mit `completion_chat: true` (inkl. 2 Audio-Chat-Hybride `voxtral-small-*`), 5 TTS, 8 Offline-STT, 6 Realtime-STT, 4 Embed, 1 Moderation, 6 OCR. Aliase erscheinen als eigene Einträge (22 Alias-Gruppen über 62 Modelle – Dedup nötig). 7 Modelle mit `deprecation` + `deprecation_replacement_model`.
- **Einzige Feinheit:** 4 von 5 TTS-Modellen haben `languages: []` (leer = „nicht spezifiziert“, nicht „keine Sprachen“); `instruction` ist aktuell bei allen TTS-Modellen `false`.
- **Alias-Gruppen:** `aliases` enthält exakt die Geschwister-IDs derselben `billing_model_name`-Gruppe; es gibt **kein Feld, das den kanonischen Repräsentanten markiert** – die Dedup-Konvention muss daher definiert werden (siehe 5.2).

---

## 3. Verbindliche Produktentscheidungen (vom Auftraggeber)

1. **Eigene Implementierung**, keine Beziehung zu SnarfNL/HA_MistralAI.
2. **Subentry-Struktur** statt alles unter einem Haupteintrag (Kernanforderung).
3. **Kein Runtime-Lernmechanismus** für Modell-Capabilities (von Auftraggeber aus UX-Gründen verworfen).
4. **Keine statische, gepflegte Capability-Matrix** pro Modell (Wartungsaufwand verworfen) – stattdessen API-gesteuert (siehe 5.2).
5. **Eigener schlanker API-Client** statt offiziellem SDK (Begründung siehe 5.3); eine separate PyPI-Library wird **zunächst nicht** angelegt (Client bleibt vorerst im Integration-Paket, auslagerbar konzipiert).
6. **Quality Scale so vollständig wie möglich** anstreben; Strict Typing (Platinum) **von Anfang an** mitdenken.

---

## 4. Ist-Analyse der bestehenden Community-Integration (nur Negativbeispiel)

`SnarfNL/HA_MistralAI` (Domain `mistral_conversation`, Stand der Analyse: Version 2026.12.01):

- Ein Config Entry (API-Key + Region in `data`), **alle** Einstellungen (Modell, Prompt, Temperatur, Web-Search, TTS-Modell/Voice/Gain, STT-Modell) in **einem großen Options-Flow**.
- `PLATFORMS = ["ai_task", "button", "conversation", "stt", "tts"]` – alles hängt an einem Eintrag; pro Entry genau ein Agent/eine Stimme/ein STT.
- **Keine Subentries** → mehrere Agenten mit unterschiedlichen Konfigurationen erfordern mehrere Einträge (und damit mehrere API-Keys).

Daraus abgeleitete Anforderung: Config Entry = Konto/Credentials; wiederholbare, unabhängig konfigurierbare Teile = Subentries.

---

## 5. Konzept

### 5.1 Architektur: 1 Config Entry + 4 Subentry-Typen

```
Config Entry "Mistral AI" (Konto)
├── data: api_key, api_region          # Reauth-Flow am Haupteintrag
├── runtime_data: MistralClient       # geteilter Client (typisierter ConfigEntry-Alias)
└── Subentries (unabhängig anlegbar/änderbar/löschbar, eigene Flows):
    ├── Typ "conversation"  → n ConversationEntities
    ├── Typ "ai_task"       → n AITaskEntities
    ├── Typ "tts"           → n TextToSpeechEntities
    └── Typ "stt"           → n SpeechToTextEntities
```

- Registrierung über `async_get_supported_subentry_types` im Config Flow; je Typ ein `ConfigSubentryFlow` mit `async_step_user` (Anlegen) und `async_step_reconfigure` (Ändern, via `async_update_reload_and_abort`).
- Entities werden in den Platform-`async_setup_entry` über `entry.get_subentries_of_type(<typ>)` erzeugt und mit `config_subentry_id=subentry.subentry_id` angehängt.
- **`unique_id`-Regel (korrigiert):** Die Entity-`unique_id` wird aus der **`subentry_id`** abgeleitet (stabil über Reconfigures hinweg), **nicht** von der Modell-ID – ein Modellwechsel darf die Entity samt Historie/Zustand nicht verlieren. Die Modell-ID wird nur als Daten in der Subentry gespeichert. Subentries selbst benötigen keine eigene `unique_id`.
- `strings.json` erhält einen `config_subentries`-Abschnitt je Typ (`entry_type`, `initiate_flow`, `step`).
- **Vorteil:** API-Key nur einmal pflegen; beliebig viele Agenten/Stimmen; UI-Gruppierung; Löschen einer Subentry räumt ihre Entities automatisch ab.
- Ein Eintrag unterstützt bewusst **einen** Mistral-Account; wer zwei Konten will, legt zwei Einträge an (unterschiedliche `data`, kein Konflikt mit `unique-config-entry`).

### 5.2 Modellabhängige Optionen: UI gesteuert aus `GET /v1/models`

Kernidee: Die Mistral-API liefert pro Modell maschinenlesbare Capabilities (verifiziert, siehe 2.3/Anhang A). Die Integration **pflegt keine eigene Matrix** und **lernt nichts zur Laufzeit** – sie liest die Wahrheit bei der Quelle:

- Client lädt `/v1/models` beim Setup, cached die Liste **mit Timestamp in `runtime_data`** (TTL, z. B. 24 h; Refresh bei Entry-Reload und bei abgelaufener TTL – **nicht** bei jedem Flow-Start, um Latenz und Rate-Limit-Risiko zu vermeiden).
- **Subentry-Flows filtern und bauen Formulare live aus den Daten** – Filterung **strikt über die Boolean-Flags** (`capabilities.completion_chat`, `audio_speech`, `audio_transcription`), Capabilities-Objekte nur für Optionen:
  - *Conversation/AI Task:* nur `completion_chat: true`; `reasoning_effort`-Select exakt aus `reasoning_efforts` (ausgeblendet bei `null`); Temperatur-Slider mit `default_model_temperature` als Suggested Value (Wertebereich 0.0–1.0+, Default auch 0.0 möglich); `function_calling` → LLM-API-Tools (`CONTROL`); `vision: true` → Attachments (Mechanismus siehe 5.4).
  - *TTS:* nur `audio_speech: true` **und offline-fähig** (`modes` enthält `"offline"`); **Stimm-Auswahl ist Pflichtbestandteil** (siehe unten); Sprachen/Format sind seit v1.17 keine Formular-Felder mehr (Sprache folgt der Stimme, Format ist HA-`preferred_format` pro Aufruf), Instruction-Feld nur wenn `instruction: true`. **Realtime-TTS ist out of scope** – der Modus-Selector wird nicht angeboten (kein toter UI-Code).
  - *STT:* nur `audio_transcription: true` (Offline-Modelle; Realtime-Modelle sind out of scope); keine Options-Felder seit v1.17/v1.18 (Sprache folgt der Pipeline, Diarization seit v1.18 entfernt — Nutzen null, Risiko Text-Verunreinigung).
- **TTS-Stimmauswahl (Pflicht, aus Review):** Die Mistral-API verlangt pro Speech-Request zwingend `voice_id` **oder** `ref_audio`. Der TTS-Subentry-Flow enthält daher einen **Voice-Select**, gespeist aus `GET /v2/audio/voices` (Client-Methode, siehe 5.3; Endpunkt in v1.13 von v1 auf v2 umgestellt); die Entity implementiert `async_get_supported_voices()` aus demselben Endpunkt. `ref_audio` (Voice-Cloning) ist eine spätere Option.
- **Alias-Dedup (Konvention statt Datenfeld):** Da die API keinen kanonischen Repräsentanten markiert, gilt eine deterministische Konvention: Gruppe = `billing_model_name`; angezeigter Repräsentant = datierte ID vor `-latest`-Alias, deprecated Members vermeiden, Tie-Break lexicographisch. Die **gespeicherte Modell-ID ist die vom Nutzer gewählte** (alle Aliase einer Gruppe verhalten sich identisch – gleiche Billing-Gruppe).
- **Sprachcode-Mapping:** Mistral liefert ISO-639-1 (`en`, `de`), HA erwartet eigene Sprachcodes – eine Mapping-Tabelle mit Fallback wird gepflegt; Conversation-Agents nutzen `supported_languages = MATCH_ALL`.
- **Fallback-Regel:** `null` oder leere Liste = Feld nicht anwendbar → im Flow ausblenden und Parameter **nicht mitschicken**. Niemals leere Auswahl anzeigen oder raten.
- **Offline-/Fehlerverhalten der Flows (definiert, aus Review):**
  - *Setup:* Schlägt `GET /v1/models` fehl → `ConfigEntryNotReady` (HA repeated automatisch).
  - *Flow:* Beim Anlegen des allerersten Eintrags existiert noch kein `runtime_data` – der Flow ruft die API dann direkt. Schlägt der Call fehl → Fehlerschritt mit **Retry-Option**; optional Freitext-Feld für die Modell-ID als Fallback.
  - *Cache-Nutzung:* Flows lesen aus dem Last-known-Cache (mit Ablaufmarkierung); zwischen Formularanzeige und Submit serverseitig validieren (Modell noch in der Liste? Capabilities noch gültig?).
- **Modell-Verschwinden:** Ein Modell kann ohne `deprecation`-Feld aus `/v1/models` verschwinden. Beim Setup/Reload: konfigurierte Modell-ID nicht mehr in der Liste → **Repairs-Issue** + sprechbarer Laufzeitfehler.
- **Deprecation:** Gesetztes `deprecation`-Datum → Repairs-Issue mit Hinweis auf `deprecation_replacement_model`.

**Bewusst verworfene Alternativen:**
- *Statische Capability-Matrix im Code:* Wartungsaufwand pro Modell, Doku-Drift. (Entscheidung 4)
- *Runtime-Lernmechanismus* (Parameter bei 400 streichen und cachen): schlechte UX, erster Request schlägt fehl. (Entscheidung 3)

### 5.3 API-Client

- Eigene Klasse `MistralClient` in `api.py` **innerhalb** der Integration (zunächst keine separate PyPI-Library – Entscheidung 5).
- **aiohttp über `async_get_clientsession(hass)`** (HA-idiomatisch; erfüllt faktisch Platinum `inject-websession`/`async-dependency`).
- **Plain-Dict-Parsing** statt typisierter SDK-Modelle: neue Capability-Felder der API wirken sofort, ohne auf ein SDK-Release zu warten. Das ist für das Konzept aus 5.2 der entscheidende Punkt.
- Endpunkte: `GET /v1/models` (Cache), `POST /v1/chat/completions` (inkl. SSE-Streaming), `POST /v1/audio/transcriptions` (multipart via `aiohttp.FormData`), `POST /v1/audio/speech`, **`GET /v2/audio/voices`** (page_token-cursor-paginiert; für die TTS-Stimmauswahl, in v1.13 von v1 umgestellt), optional später `POST /v1/agents/completions`.
- **SSE-Streaming:** Es gibt keinen HA-Helper dafür – der `text/event-stream` wird manuell geparst (`data:`-Prefix, `[DONE]`-Terminator), wie es bestehende LLM-Integrationen machen. Der Stream wird als **async Context-Manager** gekapselt, damit bei Abbruch (Assist-„Stop“) die Verbindung zuverlässig geschlossen wird.
- Sauber gekapselt mit eigenen Tests, so dass eine spätere Auslagerung in ein PyPI-Package möglich ist – **dann ist `py.typed` (PEP 561) Pflicht** (Platinum `strict-typing`).
- **Gegen das offizielle SDK `mistralai` gesprochen** (geprüft): httpx-basiert (Core-Reviews preferieren aiohttp-Session), typisierte Modelle können bei API-Drift hinterherhinken. Bei Bedarf revisitierbar.

### 5.4 Entity-Mapping

| Subentry-Typ | Entity-Klasse | Zentrale Methoden | Mistral-Endpunkt |
|---|---|---|---|
| `conversation` | `ConversationEntity` | `_async_handle_message(user_input, chat_log)`; `supported_languages = MATCH_ALL`; optional `supports_streaming` + `CONTROL`; Thinking-Chunks → `thinking_content` via `async_add_delta_content_stream`; **Tool-Call-Loop** für `CONTROL` (Tool-Ergebnisse zurück an Mistral, bis finale Antwort); Attachments über `ConversationInput`/`ChatLog` (kein Feature-Flag) | `POST /v1/chat/completions` (SSE) |
| `ai_task` | `AITaskEntity` | `GENERATE_DATA` → `_async_generate_data(task, chat_log)`; Struktur (Selektoren) → JSON Schema via `response_format` | `POST /v1/chat/completions` |
| `tts` | `TextToSpeechEntity` | `async_get_supported_voices(language)` (aus `/v2/audio/voices`), `async_get_tts_audio` → `("mp3", bytes)`; Voice aus Subentry-Konfiguration | `POST /v1/audio/speech` |
| `stt` | `SpeechToTextEntity` | sechs `supported_*`-Properties – **konkret deklariert:** WAV/PCM, 16 kHz, mono (Assist-Pipeline-Format), ggf. mit Konvertierungsschicht; prüft, welche Formate Mistral offline akzeptiert; `async_process_audio_stream(metadata, stream)` → `SpeechResult` | `POST /v1/audio/transcriptions` |

HA führt den Chat-Verlauf client-seitig im `ChatLog` – daher `chat/completions`, **nicht** die Conversations-API mit serverseitiger History.

### 5.5 Fehlerbehandlung und Betriebsregeln (neu in v1.1, aus beiden Reviews)

**Status-Code-Mapping:**

| Situation | Setup | Laufzeit (Assist/Aktion) |
|---|---|---|
| 401/403 (Auth) | `ConfigEntryAuthFailed` → Reauth-Flow | `HomeAssistantError` mit Reauth-Hinweis; Reauth anstoßen |
| 429 (Rate Limit) | `ConfigEntryNotReady` (mit `Retry-After`) | `HomeAssistantError`; `Retry-After` beachten, Backoff |
| 5xx / Timeout | `ConfigEntryNotReady` | `HomeAssistantError`; begrenzte Retries mit Backoff |
| Stream-Abbruch (User-Interrupt, Assist-„Stop“) | – | Context-Manager schließt die SSE-Verbindung; Abbruch sauber propagieren, kein Fehler-Log |

**Weitere Betriebsregeln:**
- **Logging-Policy:** API-Key **niemals** loggen; keine Prompts, Antworten oder Audio-Inhalte loggen – nur anonymisierte Fehlercodes/Status. Ausnahme seit v1.13: bei 4xx darf die gekürzte (300 Zeichen), vom API-Key bereinigte `message` aus dem Mistral-Fehlerkörper in der Fehlermeldung erscheinen (Diagnose von Client-Fehlern wie ungültiger Modelle/Sprachen; Secret-Freiheit durch Tests gepinnt).
- **Diagnostics (Phase 5):** Positivliste statt Blacklist; Redaction von Key, Prompts, Audio, Abrechnungsdaten.
- **Kostenkontrolle:** optionales `max_tokens`-Limit pro Subentry (Conversation/AI Task); Dokumentations-Hinweis, dass Text/Audio an eine Cloud-API gehen (Datenschutz).
- Fehler in der Conversation werden als **sprechbare `HomeAssistantError`** an die Assist-Pipeline geliefert.

### 5.6 Geplante Dateistruktur

```
custom_components/<domain>/                    # Domain-Name offen, siehe 8.1
├── manifest.json                              # config_flow, iot_class: cloud_polling (quality_scale-Feld: siehe Abschnitt 6)
├── quality_scale.yaml                         # interne Checkliste (seit v1.19 vorhanden): done/todo/exempt mit Begründungen
├── __init__.py                                # Setup/Unload, runtime_data, Platform-Forwarding, Modell-Verschwinden-Check
├── api.py                                     # MistralClient (aiohttp, plain Dicts, Models-Cache, Voices)
├── config_flow.py                             # ConfigFlow (Key+Region, Reauth) + Subentry-Registrierung
├── subentry_flows.py (oder in config_flow.py) # 4 ConfigSubentryFlows, capability-gesteuert
├── const.py
├── entity.py                                  # nicht umgesetzt: Attribute direkt in den Entities (has_entity_name, unique_id aus subentry_id)
├── conversation.py
├── ai_task.py
├── tts.py
├── stt.py
├── diagnostics.py                             # Phase 5, mit Redaction-Positivliste
├── repairs.py                                 # Deprecation- + Modell-Verschwunden-Warnungen
├── strings.json                               # config + config_subentries + entity/exception-Strings
├── icons.json                                 # todo: Icon-Translations (siehe quality_scale.yaml icon-translations)
├── brand/                                     # eigene Icons/Logo (Bronze brands)
└── translations/                              # en vorhanden; de todo
tests/                                         # pytest, hohe Abdeckung auf Flow + Client; mistral_models.json als Fixture
```

---

## 6. Quality-Scale-Strategie (in v1.1 vollständig überarbeitet)

**Rahmen (korrigiert):** Die Quality Scale ist für dieses Projekt eine **interne Selbstverpflichtung und Checkliste**. Hassfest validiert `quality_scale.yaml` und das Manifest-Tier nur für **Core-Integrationen**; bei Custom Integrations wird das Tier nicht gescort oder angezeigt. Die Tiers sind **kumulativ** – ein Tier erfordert alle Regeln des Tiers und aller darunterliegenden; „Gold auswahlweise“ ist daher keine gültige Claim-Form. Zugeordnet wird pro Regel in `quality_scale.yaml` (`done`/`todo`/`exempt` + Begründung), nicht pauschal pro Tier. Die Datei existiert seit v1.19 (zuvor nur in diesem Dokument referenziert — externer Review-Befund F6/L2); die Status-Angaben unten spiegeln ihren Inhalt.

**Korrigierte Tier-Zuordnung relevanter Regeln** (gegen die Rules-Liste verifiziert): `action-setup`, `appropriate-polling`, `docs-actions`, `docs-conditions`, `docs-high-level-description`, `docs-installation-instructions`, `docs-removal-instructions`, `docs-triggers` sind **Bronze** (nicht Gold); `docs-configuration-parameters`, `docs-installation-parameters` sind **Silver**; die übrigen `docs-*` (data-update, examples, known-limitations, supported-devices, supported-functions, troubleshooting, use-cases) sind **Gold**.

**Status pro Regel (interne Checkliste):**

- **Bronze (20):** 15 × `done` (u. a. `config-flow`, `test-before-configure`, `unique-config-entry`, `runtime-data`, `entity-unique-id`, `has-entity-name`, `common-modules`, `config-flow-test-coverage`, `brands` via `brand/`-Assets, `test-before-setup`, `entity-event-setup`; `dependency-transparency` ist mit **null externen Dependencies** trivial erfüllt; `docs-high-level-description`, `docs-installation-instructions`, `docs-removal-instructions` als `done` über das README – Custom-Äquivalent der home-assistant.io-Doku). 5 × `exempt` mit Begründung: `action-setup`, `docs-actions`, `docs-conditions`, `docs-triggers` (keine eigenen Actions/Trigger – Nutzung über die Plattform-Actions `conversation.process`, `ai_task.generate_data`, `tts.speak`) und `appropriate-polling` (kein Polling, On-Demand-Requests).
- **Silver (10):** `done`: `config-entry-unloading`, `docs-configuration-parameters`, `docs-installation-parameters` (via README), `integration-owner` (Manifest-codeowners), `reauthentication-flow`, `test-coverage` (Gate >95 %/Modul, ~99 % gesamt); `todo`: `entity-unavailable`, `log-when-unavailable` (Availability bei API-Ausfall noch nicht abgebildet); `exempt`: `action-exceptions` (keine eigenen Actions), `parallel-updates` (kein Polling, On-Demand-Requests). Details in `quality_scale.yaml`.
- **Gold (21):** `done`: `reconfiguration-flow`, `repair-issues`, `diagnostics` (Allowlist + Redaction); `todo`: `entity-translations` (Namen kommen aus Subentry-Titeln), `exception-translations` (Runtime-Fehler sind Plain-Strings; `translation_key` nur in Flow/Repairs — dokumentierte Abweichung, externer Review-Befund L3), `icon-translations` (icons.json fehlt), `entity-category`, übrige `docs-*` (Gold-Doku-Paket zurückgestellt); `exempt`: `devices`, `discovery`, `discovery-update-info` (Cloud-API), `dynamic-devices`, `stale-devices` (keine physischen Geräte), `entity-device-class` (diese Entity-Typen haben keine Device Classes), `entity-disabled-by-default` (Kernfunktionalität), `docs-supported-devices`. Details in `quality_scale.yaml`.
- **Platinum (3):** `strict-typing` **von Anfang an** (`done`: **Pyright strict** in `pyproject.toml` für `custom_components/mistral_ai` und `scripts`, Tests in Standard-Modus, CI + Pre-Commit, typisierter `type MistralConfigEntry = ConfigEntry[MistralClient]` überall; Caveat: vereinzelte begründete `# pyright: ignore[...]` an untypisierten HA-Helper-Ecken, plus die dokumentierte `reportIncompatibleVariableOverride`-Ausnahme für HA-Cached-Properties); `async-dependency` und `inject-websession` durch das aiohttp-Design erfüllt (`done`). Bei späterer Auslagerung des Clients in ein PyPI-Package wird `py.typed` (PEP 561) Pflicht.

**Manifest:** Das `quality_scale`-Feld wird nicht als sichtbarer Status geclaimt (bei Custom Integrations ohne Wirkung); `quality_scale.yaml` führt die Checkliste. Eine „Tier-Hochstufung“ ist damit kein Release-Meilenstein, sondern Spiegel des internen Stands.

---

## 7. Roadmap (Phasen, in v1.1 aktualisiert)

1. **Phase 0 – Scaffold & CI:** Ordnerstruktur, `manifest.json`, `quality_scale.yaml` (interne Checkliste), Pyright-strict-Setup, pytest-Grundgerüst, `brand/`-Assets. **Erste Entscheidung: Ziel-HA-Version = aktuelle stabile Core-Version** (Subentries seit 2025.1; Reconfigure-Schritt setzt neuere Version voraus). **Erledigt in v1.1-Tooling:** `pyproject.toml` (Ruff + Pyright strict), `pytest.ini`, `.pre-commit-config.yaml`, `scripts/quality_check.py` (Coverage-Gate >95 %/Modul, 100 % `config_flow.py`), `.github/workflows/validate.yml` (hassfest + HACS), `hacs.json`, `renovate.json`, `AGENTS.md`, `CONTRIBUTING.md`, `README.md` – analog zum Referenz-Repo `vi_climate_devices`.
2. **Phase 1 – Client:** `MistralClient` (Models-Cache mit TTL, Chat inkl. SSE als Context-Manager, Transkription via `aiohttp.FormData`, Speech, **Voices-Endpunkt**) + **Fehlerbehandlung nach 5.5** (Status-Mapping, Timeouts, Backoff) + Tests gegen gemockte Responses (Realdaten aus `mistral_models.json` als Fixture). ✅ **Erledigt** (Branch `feat/phase-1-mistral-client`): `api.py` mit allen fünf Endpunkten, Error-Taxonomie inkl. Runtime-Backoff, 35 Tests gegen `aioclient_mock` mit echter `/v1/models`-Fixture, 100 % Modul-Coverage, Quality-Gate (Ruff + Pyright strict + pytest) grün; CI um `quality-check`-Job ergänzt. Offen aus Phase 1: `config_flow` steht im Manifest vorerst auf `false` (folgt in Phase 2 mit 100 %-Pflicht).
3. **Phase 2 – Config Flow Haupteintrag:** API-Key + Region, Verbindungstest (`test-before-configure`), Reauth, `unique-config-entry`, Offline-Verhalten nach 5.2. ✅ **Erledigt** (Branch `feat/phase-2-config-flow`): `config_flow.py` mit User-Step (Key + Region global/EU/US), Reauth-Flow, Unique-ID als SHA-256 des Keys (Key selbst nie gespeichert), `strings.json` mit Selector-Übersetzungen, `async_setup_entry`/`async_unload_entry` mit `runtime_data` und Test-before-Setup; 15 neue Tests, `config_flow.py` bei 100 % Coverage (Pflicht erfüllt), 64 Tests gesamt, Gate grün. HA-2026.12-Typbesondere (`probatio`-Schemas, `ConfigFlowResult`) mit dokumentierten gezielten Pyright-Ignores gelöst. Main-Entry-Reconfigure bewusst auf Phase 3 verschoben (dort zusammen mit den Subentry-Flows).
4. **Phase 3 – Subentry-Flows:** vier capability-gesteuerte Flows (User + Reconfigure) inkl. **TTS-Stimm-Auswahl**, Alias-Dedup-Konvention, Diarize-Validierung, Sprachcode-Mapping; `strings.json`/`icons.json`; **Subentry-Schema-Versionierung/Migration** als Aufgabe. ✅ **Erledigt** (Branch `feat/phase-3-subentry-flows`): `models.py` (Capability-Helper, Dedup nach `billing_model_name` mit datierter ID vor `-latest` und ohne Deprecated, Options-Builder), `subentry_flows.py` mit Basis-Flow (Zweischritt User→Options, Reconfigure mit Voll-Replace der Daten, `_async_ensure_models` mit `cannot_connect`-Abort, Namenskollisions-Schutz über abgeleitete Subentry-`unique_id`) und vier Flows (Conversation mit Prompt/Temperature/Reasoning-Effort/Max-Tokens/LLM-API/Streaming, AI Task, TTS mit Voice-Select aus `/v1/audio/voices` inkl. Freitext-Fallback, STT mit Diarize nur bei `segment`-Granularität); `config_flow.py` registriert die vier Subentry-Typen und hat jetzt auch **Main-Entry-Reconfigure** (Key + Region, gemeinsamer Credential-Helper mit Reauth); `strings.json` um `config_subentries` (alle vier Typen inkl. Error/Abort) und Reconfigure-Texte ergänzt. 31 neue Tests (101 gesamt), `config_flow.py` 100 %, `subentry_flows.py` 99 %, Gate grün. Bewusst **offen** geblieben: Sprachcode-Mapping ISO-639-1 ↔ HA (Phase 4, Entity-Schicht) und Subentry-Schema-Versionierung/Migration (bei erster schemarelevanter Änderung in Phase 4/5 nachziehen).
5. **Phase 4 – Entities:** erst Conversation (inkl. Tool-Call-Loop), dann AI Task, TTS (mit Stimmen), STT (mit konkreter `supported_*`-Deklaration); Unique IDs aus `subentry_id`, `has_entity_name`, Unload/Reload, Modell-Verschwunden-Check. ✅ **Erledigt** (Branch `feat/phase-4-entities`): `conversation.py` (ConversationEntity mit `_async_handle_message`, ChatLog→Mistral-Message-Konvertierung in `chat.py`, Tool-Call-Loop in streaming und non-streaming Variante mit HA-seitiger Tool-Ausführung via `async_add_delta_content_stream`/`async_add_assistant_content`, thinking_content-Mapping, MAX_TOOL_CALL_ROUNDS=10 als Loop-Schutz, sprechbare HomeAssistantError bei API-Fehlern/leeren Antworten/verschwundenem Modell), `ai_task.py` (AITaskEntity GENERATE_DATA, `response_format` json_schema aus `task.structure` via `probatio.to_json_schema`, JSON-Parsing der Antwort), `tts.py` (TextToSpeechEntity mit `_attr_supported_languages`/`_attr_default_language` aus dem Modell, Voice-Cache via `_async_load_voices` beim Entity-Add da `async_get_supported_voices` in HA 2026.12 synchron ist, `async_get_tts_audio` mit ISO-639-1-Mapping), `stt.py` (SpeechToTextEntity mit supported_*=WAV/PCM/16bit/16kHz/mono, `async_process_audio_stream` → Multipart-Transkription, SpeechResult SUCCESS/ERROR), `__init__.py` (Platform-Forwarding pro Subentry-Typ via `SUBENTRY_PLATFORMS`, Update-Listener für Reload bei Subentry-Änderungen – Pattern wie Core-Integration `open_router`; deshalb nutzt der Subentry-Reconfigure-Flow jetzt `async_update_and_abort` statt `async_update_reload_and_abort`, da HA Reload+Update-Listener verbietet), Manifest-`dependencies` wurden zunächst ergänzt und nach CI-Fehlschlag wieder entfernt (Platform-Forwarding richtet die Plattformen bei Bedarf ein (lazy on demand); eager Dependencies zogen TTS/ffmpeg bei jedem Entry-Setup herein), Sprach-Mapping `to_iso639_1` in `models.py`. 49 neue Tests (160 gesamt), 100 % Coverage auf allen Modulen außer der abstrakten NotImplementedError-Zeile, Gate grün. Dev-Dependencies um die Platform-Integrations-Requirements ergänzt (hassil, home-assistant-intents, gazetteer-matcher, mutagen, ha-ffmpeg) – für Entity-Tests und CI nötig.
6. **Phase 5 – Komfort:** Repairs (Deprecation + verschwundene Modelle), README (Installation/Konfiguration/Troubleshooting/Beispiele/Datenschutz-Hinweis), Diagnostics mit Redaction-Positivliste, Logging-Policy durchsetzen. ✅ **Erledigt** (Branch `feat/phase-5-comfort`): `repairs.py` mit `async_check_subentry_models` (Issues `model_gone_<subentry_id>` und `model_deprecated_<subentry_id>` inkl. Ersatzmodell-Hinweis, automatisches Clearing nach Reload, Subentries ohne Modell werden übersprungen), Aufruf aus `async_setup_entry` mit der dort bereits gefetchten Modellliste; `diagnostics.py` mit Positivliste (Entry-/Subentry-Stammdaten, Cache-Anzahl) und Redaction von API-Key und Prompt; `strings.json` um den `issues`-Abschnitt ergänzt; `README.md` von „in development“ auf „pre-release“ mit HACS-/manueller Installation, Funktionsumfang, Konfiguration, Kostenkontrolle, Limitations und Troubleshooting. 7 neue Tests (182 gesamt), 100 % Coverage auf `repairs.py` und `diagnostics.py`, Gate grün.
7. **Phase 6 – Feinschliff:** >95 % Testabdeckung, ggf. HACS-Release. ✅ **Erledigt** (Branch `feat/release-0.2.0`): Testabdeckung liegt bei 99 % gesamt (100 % je Modul außer der abstrakten NotImplementedError-Zeile in `subentry_flows.py`, Gate >95 %/Modul erfüllt); Release 0.2.0 vorbereitet: Version in `pyproject.toml` und `manifest.json` auf 0.2.0 angehoben (AGENTS-Release-Regel: aligned), Mindest-HA-Version 2026.12.0 in `hacs.json` festgelegt (entschieden in Phase 6 gemäß offener Punkt 8.6; entwickelt/getestet gegen 2026.12.4; das Manifest-Feld `homeassistant` ist für Custom Integrations kein valider Key – hassfest lehnt es ab), Release-Notes `release-notes/v0.2.0.md` nach AGENTS-Format, README-Status auf „released (0.2.0)“ umgestellt. Tag `v0.2.0` und GitHub-Release mit `mistral_ai.zip`-Asset (HACS `zip_release`) nach Merge des Release-PRs.

---

## 8. Offene Punkte / zu verifizieren

1. **Domain-Name:** **entschieden: `mistral_ai`** (Unterscheidung zu SnarfNL/Domain `mistral_conversation`; Scope-Differenzierung über 4 Plattformen und Subentry-Architektur). **Repo-Name:** **entschieden: `ha-mistral-integration`** (Community-Bezug über „ha-“, ausreichender Abstand zu `HA_MistralAI`; „hass“-Prefix und „assist“ im Namen wurden wegen Marken-/Zugehörigkeitsrisiko verworfen). README enthält den ausdrücklichen Disclaimer: „Please note this is not an officially supported integration and is not affiliated with Mistral AI in any way.“
2. **Temperature bei Mistral 5 Flash/Nano (Verifikationsfrage):** Die API meldet für beide `default_model_temperature: 1.0`. Ob der Parameter `temperature` in Requests an diese Modelle tatsächlich akzeptiert wird, ist damit **nicht** entschieden – zu verifizieren per Probe-Request (`POST /v1/chat/completions` mit `temperature` gegen `mistral-5-flash`). Ergebnis bestimmt, ob das Temperatur-Feld für diese Modelle angezeigt wird.
3. **`GET /v2/audio/voices`:** **Erledigt in v1.13.** Response-Struktur verifiziert (`data`-Liste mit `id`/`name`/`type`/`slug`/`languages`, `next_page_token`-Cursor; Ground Truth: produktiv laufende SnarfNL-Integration + Mistral-Doku). `id` ist die `voice_id` für die Synthese; `speaker_id_vocab_size` aus den Modell-Capabilities ist nur Metadatum und wird nicht für das Mapping benötigt. v1 ist deprecated und wird am 31.3.2027 abgeschaltet.
4. **Realtime-Modelle** (STT `voxtral-*-realtime-*`, TTS `modes: ["realtime"]`): bewusst **out of scope** für den Anfang.
5. **TTS `instruction`:** aktuell bei allen Modellen `false` – Feld bleibt ausgeblendet und erscheint bei künftigen Modellen automatisch (Konsequenz aus 5.2).
6. **Ziel-HA-Version:** **entschieden: entwickelt und getestet gegen HA 2026.12.4** (aktuelle stabile Core-Version, pytest-homeassistant==2026.12.4); Subentries und Subentry-Reconfigure sind darin verfügbar. **Mindestversion für HACS-Nutzer (in Phase 6 festgelegt): 2026.12.0**, eingetragen in `hacs.json` (`homeassistant`). Das Manifest-Feld `homeassistant` ist für Custom Integrations kein valider Key (hassfest lehnt es ab) – die Mindestversion wird ausschließlich über `hacs.json` gesteuert.
7. **Rate Limits/Kosten** der API im Betrieb beachten (besonders Streaming und STT/TTS pro Assist-Pipeline-Lauf); `max_tokens`-Limit als Kostenhebel ist in 5.5 vorgesehen.

---

## 9. Review-Fragen (Status: von beiden Reviews beantwortet)

Die ursprünglichen Review-Fragen (Subentry-Modellierung, capability-gesteuerte Flows, Entity-Mapping, Quality Scale, API-Client, Vollständigkeit, Quellen) wurden von **beiden** Review-Agenten (GLM 5.3 und Mistral Large 4) unabhängig beantwortet. Konsens: Architektur und Entity-Mapping sind dokukonform; die bemängelten Lücken (Fehlerbehandlung, TTS-Stimme, Offline-Verhalten, Datenkorrekturen, Quality-Scale-Formulierung) sind in v1.1 eingearbeitet – Zuordnung der einzelnen Änderungen zu den Findings siehe Changelog (Abschnitt 10). Bei einem weiteren Review gelten die Fragen als Prüfraster weiter.

---

## 10. Changelog v1.1 (Review-Einarbeitung)

Referenzen: **G** = Review GLM 5.3 (Finding-Nummer), **L** = Review Mistral Large 4 (Finding-Nummer).

| Änderung in v1.1 | Adressiert |
|---|---|
| Neuer Abschnitt 5.5 „Fehlerbehandlung und Betriebsregeln“ (Status-Mapping, SSE-Abbruch, Logging-Policy, Diagnostics-Redaction, Kostenkontrolle) | G-F2, G-F16, L-F3, L-F6, L-F13 |
| TTS-Stimmauswahl als Pflichtbestandteil (Flow + Entity + Voices-Endpunkt in Phase 1/3) | G-F1, L-F14 |
| Offline-/Cache-Verhalten der Flows definiert (TTL, Erst-Flow ohne runtime_data, Retry, serverseitige Validierung) | G-F6, L-F4 |
| `unique_id` aus `subentry_id` statt Modell-ID; Subentries ohne eigene unique_id | G-F5, L-F6 |
| Alias-Dedup als definierte Konvention (kein „kanonisches“ Datenfeld); gespeicherte ID = Nutzerwahl | G-F4, L-F6 |
| Datenkorrekturen in 2.3/Anhang A: Transkriptions-Kopplung (Realtime-Modelle), 41 Chat-Modelle, Temperaturwerte 0.0/0.2/0.3/1.0, Modellverteilung, Filter strikt über Boolean-Flags | G-F3, G-F8, G-F10, L-F5, L-F7 |
| Quality-Scale-Sektion überarbeitet: korrekte Tier-Zuordnung (docs-*/action-setup/appropriate-polling = Bronze), kumulative Tier-Logik, Custom-Integrations-Rahmen (interne Checkliste statt sichtbares Tier) | G-F9, L-F1, L-F2, L-F10 |
| Diarize↔`segment`-Validierung (Flow + Client) | G-F7 — **entfallen in v1.18** (Diarization komplett entfernt, Entscheidung Produktbesitzer) |
| Sprachcode-Mapping ISO-639-1 ↔ HA-Codes | L-F8 |
| Attachments-Mechanismus präzisiert (kein Feature-Flag, über `ConversationInput`/ChatLog); Tool-Call-Loop explizit | L-F12, G-(c)3 |
| STT-`supported_*` konkret deklariert (WAV/PCM/16 kHz/mono, ggf. Konvertierung) | G-F12, L-(c)3 |
| TTS-Realtime out of scope deklariert (kein toter Modus-Selector) | G-F13, L-F9 |
| Modell-Verschwinden ohne `deprecation`-Feld → Repairs-Check beim Reload | G-F15 |
| Ziel-HA-Version als erste Phase-0-Entscheidung; Subentry-Schema-Versionierung/Migration als Aufgabe | G-F14, L-F13 |
| Offener Punkt 8.2 umformuliert (Verifikationsfrage statt Verweis auf nicht existierende Annahme) | G-F11 |
| SSE manuelles Parsen + `aiohttp.FormData` als Implementierungsnotizen in 5.3 | L-F11 |
| **v1.2:** Verbindliches Projekt-Tooling angelegt (Domain `mistral_ai` entschieden): `pyproject.toml` (Ruff + Pyright strict, Python 3.14+, null Runtime-Dependencies), `pytest.ini`, `.pre-commit-config.yaml`, `scripts/quality_check.py` (Coverage-Gate), `.github/workflows/validate.yml`, `hacs.json`, `renovate.json`, `.gitignore`, `LICENSE`, `AGENTS.md`, `CONTRIBUTING.md`, `README.md` – analog zum Referenz-Repo `ignazhabibi/vi_climate_devices`; Strict-Typing von mypy auf Pyright umgestellt | Auftraggeber-Entscheidung (gleiches Tooling wie Referenz-Repo) |
| **v1.3:** PR-#1-Review-Findings eingearbeitet (beide Dual-Reviews): Streaming-eigener Timeout ohne Total-Limit (`STREAM_CONNECT_TIMEOUT`/`STREAM_SOCK_READ_TIMEOUT`), Stream-Pfad mit voller Error-Taxonomie (429 → `MistralRateLimitError`, 5xx/Transport → `MistralConnectionError`, Cancellation ungewrappt), JSON-/Base64-/SSE-Parserfehler als `MistralError`, Setup-429 mit Retry-After-Hinweis, Cache-Accessoren geben Kopien, `async_validate_api_key` füllt den Cache, negative Retry-After-Werte → `None`, CONTRIBUTING um `quality-check`-Job ergänzt. Akzeptierte Findings (PEP-758-Syntax durch `ruff format`, POST-Retry-Tradeoff im Docstring, Jitter vorerst weggelassen) im PR #1 dokumentiert | GLM-5.3-Review PR #1 (H1, M1–M3, N2–N6), Mistral-Large-4-Review PR #1 (F1–F10) |
| **v1.4:** PR-#3-Review-Findings eingearbeitet (beide Dual-Reviews, empirisch gegen HA 2026.12.4 bestätigt): Reauth setzt die `unique_id` jetzt mit (`unique_id=`-Parameter) und prüft Kollisionen nur gegen **andere** Entries (Form-Fehler statt hartem Abort, eigener Entry ausgenommen); Region ist im Reauth änderbar (Validierung + `data_updates`); leere Keys werden ohne API-Call abgelehnt; Region bleibt bei Validierungsfehlern erhalten; strings.json um Reauth-Region und `already_configured`-Fehler ergänzt; AGENTS.md/CONTRIBUTING.md an die dokumentierten Pyright-Ignores angeglichen; 6 neue Randfall-Tests inkl. Snapshot-Test | GLM-5.3-Review PR #3 (H-1, M-1, M-2, N-1–N-4), Mistral-Large-4-Review PR #3 (H1, H2, M1, M2, N1, N2) |
| **v1.5:** Phase 3 implementiert (Subentry-Flows + Main-Entry-Reconfigure): `models.py` Capability-Helper mit Dedup-Konvention (Repräsentant = datierte ID vor `-latest`, Deprecated vermieden, Tie-Break lexicographisch – verifiziert: 5 TTS-Modelle → 3 Selector-Optionen); Basis-Subentry-Flow mit `_async_ensure_models` (Cache nach Entry-Reload sicher füllen, `cannot_connect`-Abort), Namenskollisions-Schutz (abgeleitete `unique_id` aus Typ+Name, Kollision = Form-Fehler statt `HomeAssistantError` beim Finish), Reconfigure mit Voll-Replace; TTS-Voice-Select mit defensivem Parsing + Freitext-Fallback; STT-Diarize nur mit `segment`-Granularität; Main-Entry-Reconfigure über gemeinsamen Credential-Helper mit Reauth (Kollisionsprüfung nur gegen andere Entries, `unique_id=`-Update); `strings.json` um `config_subentries` + Reconfigure ergänzt | Roadmap Phase 3; offene Punkte 8.6 (Ziel-HA-Version: entwickelt gegen HA 2026.12.4) |
| **v1.6:** PR-#4-Review-Findings eingearbeitet (beide Dual-Reviews, beide Bugs empirisch von den Reviewern reproduziert): Reconfigure übergibt jetzt die abgeleitete `unique_id` an `async_update_reload_and_abort` (Rename hält den Namens-Guard konsistent – Regressionstests: Rename aktualisiert unique_id, alter Name wieder frei, Kollision weiter abgelehnt); TTS-Options-Schritt fängt `HomeAssistantError` von `/v1/audio/voices` ab und fällt auf das Freitext-Stimmfeld zurück (500-Test); LLM-API-Feld nur noch bei `function_calling: true` und mit explizitem Opt-out (Leerwert = keine HA-Tools); TTS-`instruction`-Feld erscheint bei `instruction: true` (Client `async_speech` mit `instruction`-Parameter); Namens-Input wird gestrippt; Fehlerpfad im User-Step behält die Eingabe (suggested); Suggested-Werte werden gegen die Optionsliste des (neuen) Modells gefiltert (Sprache, Stimme, LLM-API). **Akzeptierte Abweichungen (dokumentiert):** Modell-Fetch-Fehler im Flow abortet mit `cannot_connect` statt Retry-Formular (Retry = Flow erneut öffnen); 401/403 im Subentry-Flow mapped auf `cannot_connect` statt Reauth-Hinweis (Reauth läuft über den Haupteintrag); `/v1/audio/voices` wird nur seitenweise (erste Cursor-Seite) gelesen – Freitext-Fallback mildert ab, Cursor-Folgen nach Klärung der Response-Struktur (offener Punkt 8.3) | GLM-5.3-Review PR #4 (F1–F8), Mistral-Large-4-Review PR #4 (F1–F7) |
| **v1.7:** Phase 4 implementiert (Entities): Conversation-Entity mit Tool-Call-Loop (streaming + non-streaming, HA-seitige Tool-Ausführung via ChatLog), AI-Task-Entity mit JSON-Schema-response_format, TTS-Entity mit Voice-Cache (HA 2026.12: `async_get_supported_voices` synchron + `_attr_default_language` Pflicht), STT-Entity mit Assist-Standard-Audioformat; Platform-Forwarding + Update-Listener (Pattern wie Core `open_router`), Subentry-Reconfigure auf `async_update_and_abort` umgestellt (HA verbietet Reload bei Update-Listenern); Sprach-Mapping ISO-639-1; Manifest-Dependencies für die vier Plattformen; Dev-Dependencies um Platform-Requirements ergänzt | Roadmap Phase 4 |
| **v1.8:** PR-#5-Review-Findings eingearbeitet (beide Dual-Reviews): Entities werden mit `config_subentry_id` verknüpft (Registry-Einträge gehören zur Subentry und werden beim Löschen aufgeräumt); `async_unload_entry` entlädt immer alle bekannten Plattformen (Löschen der letzten Subentry eines Typs leaked keine Entity mehr – Regressionstest); Diarize sendet jetzt `timestamp_granularities=segment` (Mistral-Pflicht, Client-Korrektur aus §5.2); `_final_text` sucht nur im Content des aktuellen Turns (keine veralteten Antworten bei persistenter Conversation – reproduziert von beiden Reviewern); `CONTROL` nur bei konfigurierter LLM-API; Runtime-401/403 startet in allen vier Entities die Reauth (`async_start_reauth`) mit sprechbarem Fehler; Streaming flushd ausstehende Tool-Calls am Stream-Ende; Tool-Calls ohne konfigurierte LLM-API werden als sprechbarer Fehler statt ValueError behandelt; AI-Task strippt Markdown-Code-Fences; TTS prüft leere Voice-Konfiguration und loggt Voice-Lade-Fehler; Nicht-Bild-Attachments werden abgelehnt; Default-Sprachliste mit `en` zuerst; pyproject-Kommentar zu den Pyright-Ignores aktualisiert. **Akzeptiert/dokumentiert:** Main-Entry-Reauth behält `async_update_reload_and_abort` (Entry kann im SETUP_ERROR-Zustand ohne Listener sein; Doppel-Reload ist benign und durch setup_lock serialisiert – HA loggt es für Custom Integrations nur); TTS/STT-Entities bei verschwundenem Modell → Repairs-Handling in Phase 5 | GLM-5.3-Review PR #5 (F1–F12), Mistral-Large-4-Review PR #5 (F1–F8) |
| **v1.9:** Phase 5 implementiert (Komfort): `repairs.py` erstellt/löscht Repairs-Issues für verschwundene (`model_gone`) und deprecated (`model_deprecated`, mit Ersatzmodell-Hinweis) Modelle pro Subentry, aufgerufen aus `async_setup_entry` mit der bereits gefetchten Modellliste (kein zusätzlicher API-Call); `diagnostics.py` mit Positivliste statt Blacklist und Redaction von API-Key/Prompt (`**REDACTED**`, Tests prüfen Serialisierung auf Secret-Freiheit); `strings.json`-Issues-Texte; README auf Pre-Release-Stand (Installation via HACS/Manuell, Funktionsumfang, Konfiguration, Kostenkontrolle, Limitations, Troubleshooting, Datenschutz-Hinweis inkl. Mistral-Disclaimer). 7 neue Tests (182 gesamt), Gate grün | Roadmap Phase 5 |
| **v1.10:** PR-#6-Review-Findings eingearbeitet (beide Dual-Reviews): Diagnostics stürzt bei nicht geladenem Entry nicht mehr ab (`runtime_data`-Guard über `ConfigEntryState.LOADED`, Client-Block wird ausgelassen – von beiden Reviewern reproduziert); TTS-`instruction`-Freitext wird in Diagnostics jetzt ebenfalls redacted (Leak von Mistral-Large-4 reproduziert); Repair-Issue-Texte vollständig in `strings.json` (zwei Translation-Keys `model_deprecated`/`model_deprecated_replacement` statt englischer Prosa im Placeholder); **`translations/en.json` wird jetzt mitgeliefert** – HA lädt zur Runtime ausschließlich `translations/<lang>.json`, nicht `strings.json`; ohne die Datei wären alle Flow-/Issue-Texte zur Runtime rohe Keys (präexistierend seit Phase 2, von Mistral-Large-4 gefunden; Auflösung der Issues-/Config-Keys inkl. Placeholder lokal verifiziert); Pyright-Ignore in `diagnostics.py` in `pyproject.toml` dokumentiert; neuer Test für deprecated-ohne-Ersatzmodell. **Akzeptiert/dokumentiert:** Diagnostics-Tests nutzen explizite Asserts statt Snapshots (für Redaction-Prüfung aussagekräftiger; bewusste Abweichung von der CONTRIBUTING-Snapshot-Regel) | GLM-5.3-Review PR #6 (F1–F7), Mistral-Large-4-Review PR #6 (F1–F6) |
| **v1.11:** Phase 6 (Release-Vorbereitung) abgeschlossen: Version 0.2.0 in `pyproject.toml` und `manifest.json` aligned angehoben (erste versionierte Release, Entscheidung Produktbesitzer); Mindest-HA-Version 2026.12.0 in `hacs.json` festgelegt (offener Punkt 8.6 entschieden; Manifest-Feld `homeassistant` von hassfest abgelehnt); Duplicate-Translation-Warnings in `strings.json` über `[%key:...]`-Referenzen aufgelöst, `translations/en.json` mit zur Build-Zeit aufgelöstem Text generiert (Core-Pattern: Referenzen in `strings.json`, aufgelöster Text in `en.json` – zur Runtime verifiziert); Release-Notes `release-notes/v0.2.0.md` im AGENTS-Format (`# Changelog` + Sektionen, Einträge mit Short-SHA und PR-Link); README-Status von „pre-release“ auf „released (0.2.0)“ umgestellt; Tag `v0.2.0` + GitHub-Release mit `mistral_ai.zip`-Asset nach Merge geplant | Roadmap Phase 6; Entscheidung Produktbesitzer (Version 0.2.0 stabil, Min-HA 2026.12.0, Release veröffentlichen) |
| **v1.12:** Hotfix 0.2.1 (PR #8, Dual-Review GLM 5.3 + Mistral Large 4, beide request changes mit identischem High-Finding): Produktions-Pipeline-Fehler `TypeError: cannot use 'homeassistant.helpers.selector.SelectSelector' as a set element` — Tool-Parameter-Schemas integrationsdefinierter Tools und AI-Task-Structures enthalten Selector-Instanzen, die ohne den `custom_serializer` der bereitstellenden LLM-API nicht zu JSON Schema konvertieren (probatio wirft auf dem unhashable Selector). Fix nach Core-Pattern (google/anthropic/open_router): `chat.py` `tools_to_mistral` reicht `custom_serializer` durch, `conversation.py` übergibt `chat_log.llm_api.custom_serializer or llm.selector_serializer`, `ai_task.py` konvertiert `task.structure` mit `chat_log.llm_api.custom_serializer if chat_log.llm_api else llm.selector_serializer`. Regressionstests auf Unit- und End-to-End-Ebene (schlagen auf Base mit dem exakten Produktions-TypeError fehl). Release 0.2.1 mit korrigiert gebautem Zip (Dateien an der Wurzel, Lektion aus dem v0.2.0-Zip-Fehler) | Produktions-Traceback via HA-MCP analysiert; GLM-5.3-Review PR #8, Mistral-Large-4-Review PR #8 |
| **v1.13:** Hotfix 0.2.2 (PR #10, Dual-Review): Produktionsbefunde via HA-MCP analysiert. **TTS:** Stimmenliste blieb leer, weil der Client den deprecated Endpunkt `GET /v1/audio/voices?cursor=...` aufrief — aktuell ist `GET /v2/audio/voices` mit `page_token`-Cursor (Ground Truth: produktiv laufende SnarfNL-Integration + Mistral-Doku; v1 wird am 31.3.2027 abgeschaltet). Folge: HA rendert Freitext statt Dropdown, Subentry wurde mit leerer Stimme gespeichert, Runtime warf „No voice is configured“. Fix: v2-Endpunkt mit begrenztem Cursor-Folgen (`page_size`/`type=all`/`page_token`, Repeat-Token-Schutz), Flow lehnt leere Stimme ab (`voice_required`), Entity strippt die Stimme und warnt bei leerer Liste. **STT:** HTTP 400 bei der Transkription — Ursache aus der Ferne nicht sicher bestimmbar, daher loggt der Client jetzt die `message` aus Mistral-Fehlerkörpern (gekürzt, API-Key defensiv gescrubt, Tests sichern die Secret-Freiheit) und sendet korrekte Audio-Content-Types statt `application/octet-stream`. Nächster Produktionslauf nennt die genaue 400-Ursache im Log | Produktions-Logs + Diagnostics via HA-MCP; Mistral-Doku; SnarfNL/HA_MistralAI als Referenz |
| **v1.14:** Release 0.2.2 verpackt (PR #11): Version-Bump in `pyproject.toml`/`manifest.json`, Release-Notes `release-notes/v0.2.2.md`, README-Status auf 0.2.2; enthält den Hotfix aus PR #10 (TTS-Stimmen via v2-Endpunkt, STT-Feuerdiagnose) | Roadmap Release-Prozess; Entscheidung Produktbesitzer |
| **v1.15:** Hotfix 0.2.3 (PR #12, Dual-Review): Drei Produktionsbefunde via HA-MCP und Logs analysiert. **STT:** HA liefert der STT-Entity rohe PCM-Daten (kein RIFF-Header), während die Metadaten `format=wav` deklarieren — Mistral antwortete HTTP 400 „Audio input could not be decoded“. Fix: `_ensure_wav_container` wrappt rohes PCM anhand der `SpeechMetadata` (Kanäle/Bitrate/Samplerate) in einen WAV-Container, bereits vorhandene RIFF-Daten werden unverändert durchgereicht. **TTS:** „Unsupported options: voice“ — die Entity deklarierte `supported_options` nicht und ignorierte `options["voice"]`; jetzt deklariert sie `TextToSpeechCommonOption.VOICE`, setzt `default_options` auf die konfigurierte Stimme (Vorbelegung im Pipeline-Dialog) und der Per-Call-`options["voice"]` überschreibt die konfigurierte Stimme. **Stimmenauswahl:** Die Stimme muss zur Pipeline-Sprache passen — `voice_options` labelt jetzt mit Sprachcodes (z. B. „Lars (DE)“), `async_get_supported_voices` sortiert sprachpassende Stimmen stabil nach vorn. Qualitätsgate grün (210 Tests, alle geänderten Module 100 % Coverage) | Produktions-Logs + Diagnostics via HA-MCP; HA-Core-Quellen (assist_pipeline/websocket_api.py, tts/__init__.py, tts/entity.py); Entscheidung Produktbesitzer |
| **v1.16:** Release 0.2.3 verpackt (PR #13): Version-Bump in `pyproject.toml`/`manifest.json`, Release-Notes `release-notes/v0.2.3.md`, README-Status auf 0.2.3; enthält den Hotfix aus PR #12 (STT-WAV-Container für rohes PCM, TTS-Voice-Option mit Default und Per-Call-Override, sprachlabelte und sprachsortierte Stimmen) | Roadmap Release-Prozess; Entscheidung Produktbesitzer |
| **v1.17:** Hotfix (PR #14, Dual-Review): Vier Produktionsbefunde. **Thinking-Blöcke:** Reasoning-Modelle liefern `content` als Liste typisierter Blöcke (`text`/`thinking`); der Streaming-Pfad serialisierte die Liste mit `str()` in den Antworttext, wodurch Thinking-Reprs mit vorgelesen wurden. Fix: `extract_content_text` (chat.py) extrahiert nur `text`-Blöcke, thinking-Blöcke werden verworfen; gilt für Streaming, Non-Streaming und AI-Tasks. **TTS-Format:** Format-Dropdown aus dem Flow entfernt (kein Core-TTS-Integration bietet einen; OpenAI nutzt die HA-Standard-Option `preferred_format` pro Aufruf, Default mp3). Entity folgt dem OpenAI-Muster: `PREFERRED_FORMAT` in `supported_options` deklariert (HA poppt die Option sonst vor dem Entity-Call — Review-Finding) und im `default_options`-Default mp3; pro Aufruf werden nur abspielbare Container-Formate (wav/mp3/flac/opus, ogg→opus) honored, Rest → mp3; HA konvertiert bei Mismatch selbst per ffmpeg. **Sprache folgt der Stimme/Pipeline:** TTS-Sprachfeld war toter Code, STT-Sprachfeld überschrieb die Pipeline-Sprache (Footgun) — beide Felder entfernt. TTS: `supported_languages`/`default_language` folgen den Sprachcodes der konfigurierten Stimme (Cache-Invalidierung nach Stimmen-Load), Synthese-Sprache wird auf die Stimmen-Sprachen geclampt. STT: Transkriptions-Sprache folgt immer `metadata.language`. Gespeicherte Felder alter Configs werden ignoriert (keine Fallbacks, noch nicht live). **Diarization:** Erklärungstext im STT-Flow ergänzt (für Sprachassistenten aus lassen) | Produktions-Debug-Ausgabe via HA-MCP; Mistral-Doku Reasoning; HA-Core-Vergleich (openai_conversation, google_generative_ai_conversation, elevenlabs, tts/__init__.py Options-Pop, SnarfNL/HA_MistralAI); Entscheidung Produktbesitzer |
| **v1.18:** Aufräumen (PR #15, Dual-Review): Speaker-Diarization komplett entfernt — die Option brachte keinen Nutzen (Sprecher-Info aus `segments` wurde nirgends verarbeitet oder angezeigt, HA-SpeechResult hat kein Sprecher-Konzept) und nur Risiko (Sprecher-Labels können den an den Conversation-Agenten gereichten Text verunreinigen). Entfernt: Flow-Feld + Erklärtext, Entity-Logik, Client-Parameter `diarize`, `CONF_DIARIZE`, die nur dafür vorhandenen Model-Helper (`stt_supports_diarization`, `stt_timestamp_granularities`), Strings und Tests. Neu: `async_step_options` überspringt leere Options-Schemas und schließt den Flow direkt ab (STT-Flow: Name + Modell → fertig, kein leeres Formular) | Entscheidung Produktbesitzer |
| **v1.19:** Externe Review-Befunde aufgearbeitet (PR #16, Dual-Review): **Thinking-Replay (F2/M1):** Reasoning-Modelle liefern Thinking als ThinkChunk-Blöcke; neu `extract_content_parts` (chat.py) trennt Text und Thinking — Thinking lands in HA-`thinking_content` (wird nicht vorgelesen, Antworttext bleibt sauber) und wird im Multi-Turn als eine führende ThinkChunk-Blockliste zurückgespielt (Mistral-Doku: Replay Pflicht, sonst Qualitätsverlust bis 400er; String-Felder reasoning_content/reasoning bleiben Fallback). **Temperatur (F3/L4):** Slider-Max 1.5 → 1.0 (Modell-Defaults 0–1.0). **PLAN-Drift (F6/L2):** `quality_scale.yaml` als ehrliche interne Checkliste nachgeliefert (54 Regeln mit done/todo/exempt + Begründung, Tiers gegen contributors.home-assistant.io verifiziert); §5.6/§6 an die Realität angepasst (icons.json/de.json/entity.py als todo bzw. nicht umgesetzt markiert; exception-translations/entity-translations ehrlich als todo statt „Mechanismus von Anfang an“ — L3 als dokumentierte Abweichung). **Offen bleibt:** Brand-Assets (F7, Platzhalter), Gold-Doku-Paket, entity-unavailable/log-when-unavailable, exception-translations-Umstellung | Externe Code-Reviews (zwei unabhängige Komplett-Reviews main @ 89e759a); Mistral-Doku Reasoning; Entscheidung Produktbesitzer |

---

## Anhang A: Verifiziertes Response-Schema von `GET /v1/models` (korrigiert in v1.1)

Aus der echten Antwort (71 Modelle, `mistral_models.json`). Alle Einträge haben diese 19 Top-Level-Felder:

| Feld | Typ / Beispiel | Nutzung im Konzept |
|---|---|---|
| `id` | `"mistral-5-flash"` | Modellauswahl; gespeicherte ID = Nutzerwahl |
| `capabilities` | Objekt mit **15 Booleans**: `completion_chat`, `function_calling`, `reasoning`, `completion_fim`, `fine_tuning`, `vision`, `ocr`, `classification`, `moderation`, `embedding`, `audio`, `audio_transcription`, `audio_transcription_realtime`, `audio_speech`, `unified_resources` | **Filter strikt über diese Flags**; Capabilities-Objekte nur für Optionen |
| `reasoning_efforts` | `["low","high","max"]` oder `null` | Reasoning-Select (ausgeblendet bei `null`) |
| `default_model_temperature` | `0.0` / `0.2` / `0.3` / `1.0` / `null` (null nur bei Embed/Moderation) | Temperatur-Slider + Suggested Value |
| `audio_speech_capabilities` | `{modes, instruction, conversation_history, expressiveness, phoneme_hints, languages, response_formats, speaker_id_vocab_size}` oder `null` | TTS-Formular (Stimme, Instruction; Sprachen/Format seit v1.17 keine Felder mehr); `modes` für Offline-Filter |
| `audio_transcription_capabilities` | `{modes, diarization, speaker_references, context_bias, turn_detection, timestamp_granularities, languages, multi_language, streaming_delays_ms}` oder `null` – **Achtung:** bei Realtime-Modellen gefüllt, obwohl `audio_transcription: false` | STT-Formular; nie als Filterkriterium |
| `aliases` | `["mistral-5-0-flash"]` | Dedup über definierte Konvention (Gruppe = `billing_model_name`) |
| `deprecation`, `deprecation_replacement_model` | Datum / Modell-ID oder `null` | Repairs-Issue; zusätzlich Reload-Check auf verschwundene Modelle |
| `max_context_length`, `max_images` | `1048576`, `100` | Kontextlimit, Vision |
| `name`, `description`, `released_at`, `type`, `billing_model_name`, `created`, `object`, `owned_by` | Metadaten | Anzeige, Diagnostik, Dedup-Gruppierung |

**Fallback-Regel:** `null`/leere Liste → Feld ausblenden, Parameter nicht senden. **Filter-Regel:** ausschließlich über die Boolean-Flags in `capabilities`.
