# Connector for Mistral AI

Use [Mistral AI](https://mistral.ai) models in Home Assistant: talk to your
smart home through Assist, let automations generate text and data, and give
your voice assistant a voice and ears.

> [!NOTE]
> This is a community project. It is not affiliated with, maintained by, or
> supported by Mistral AI or Home Assistant.

> [!CAUTION]
> **Privacy and costs:** Everything you send through this integration is
> processed in the Mistral cloud, and Mistral bills the usage to your account.
> See [Privacy and costs](#privacy-and-costs).

## What you can do with it

| You add | You get |
| --- | --- |
| **Conversation agent** | A chat and voice assistant for Assist that can answer questions and, if you allow it, control your home |
| **AI task** | An entity your automations and scripts can ask to write text or return structured data |
| **Text-to-speech** | A voice for Assist and for announcements on your media players |
| **Speech-to-text** | Speech recognition for your Assist voice assistant |

You enter your API key once and can then add as many of these as you like, each
with its own model and settings. For example, you can run one agent that
controls your home next to another that only chats, or use several voices.

## Requirements

- Home Assistant 2026.12 or newer
- A Mistral AI account with API access and an API key from the
  [Mistral console](https://console.mistral.ai)
- An internet connection; there is no local fallback

## Installation

### Marketplace (recommended)

1. In Home Assistant, go to **Settings › Marketplace › Add from link**. If you
   have not connected a GitHub account to the Marketplace yet, do that first;
   it is required for adding repositories.
2. Enter `https://github.com/ignazhabibi/ha-mistral-connector` and choose
   **Integration** as the repository type.
3. Open the repository in the Marketplace and select **Install**.
4. Restart Home Assistant.

### Manual

1. [Download this repository](https://github.com/ignazhabibi/ha-mistral-connector/archive/refs/heads/main.zip)
   and unpack it.
2. Copy the folder `custom_components/mistral_connector` into the
   `custom_components` folder of your Home Assistant configuration. Create
   that folder if it does not exist.
3. Restart Home Assistant.

## Setup

### 1. Connect your account

1. Go to **Settings › Devices & services › Add integration** and search for
   **Connector for Mistral AI**.
2. Enter your API key and choose an API region:
   - **Global** is the default and a good choice for most users.
   - **EU** and **US** process requests in that region. Mistral charges more
     for these regions and offers only the models hosted there.

The connection is tested before the account is saved.

### 2. Add what you need

Open the integration and choose **Add conversation agent**, **Add AI task**,
**Add text-to-speech**, or **Add speech-to-text**. Enter a name, pick a model,
and adjust the options. You only see options the selected model supports.

| Option | Available for | What it does |
| --- | --- | --- |
| System prompt | Conversation agent | Describes how the agent should behave and answer |
| Temperature | Conversation agent, AI task | Lower values give more predictable answers, higher values more varied ones |
| Max tokens | Conversation agent, AI task | Limits the length, and therefore the cost, of each response |
| Reasoning effort | Conversation agent | How much the model thinks before it answers; more effort takes longer |
| Home Assistant LLM API | Conversation agent | Lets the agent control your home; choose **None** for an agent that only chats |
| Stream responses | Conversation agent | Shows the answer while it is being written |
| Voice | Text-to-speech | The voice to use; the label shows its languages, for example "Lars (DE)" |
| Style instruction | Text-to-speech | Describes how the voice should speak |

Speech-to-text has no further options. It uses the language of your voice
assistant.

To change something later, open the integration and reconfigure the item you
want to change. You can switch models without losing the entity or its history.

### 3. Use it in Assist

1. Go to **Settings › Voice assistants** and open or add an assistant.
2. Select your new conversation agent, speech-to-text, and text-to-speech.
3. If the agent should control your home, check which entities are exposed to
   Assist. The agent can only see and control those.

## Examples

Replace the entity IDs with your own.

### Write a morning announcement and read it aloud

```yaml
script:
  morning_announcement:
    sequence:
      - action: ai_task.generate_data
        data:
          entity_id: ai_task.my_mistral_task
          task_name: Morning announcement
          instructions: >
            Write a friendly good-morning message in two sentences.
            The weather is {{ states('weather.home') }} and it is
            {{ state_attr('weather.home', 'temperature') }} degrees outside.
        response_variable: announcement
      - action: tts.speak
        target:
          entity_id: tts.my_mistral_voice
        data:
          media_player_entity_id: media_player.kitchen
          message: "{{ announcement.data }}"
```

### Get structured data for an automation

```yaml
- action: ai_task.generate_data
  data:
    entity_id: ai_task.my_mistral_task
    task_name: Laundry advice
    instructions: >
      Should I dry my laundry outside? The weather is
      {{ states('weather.home') }}.
    structure:
      dry_outside:
        description: Whether the laundry should be dried outside
        required: true
        selector:
          boolean:
      reason:
        description: A short explanation
        selector:
          text:
  response_variable: advice
```

You can then use `{{ advice.data.dry_outside }}` in the following steps.

## Privacy and costs

- **What is sent:** your messages and prompts, voice recordings for
  speech-to-text, and the text to be spoken for text-to-speech. An agent that
  can control your home also sends information about the entities you exposed
  to Assist.
- **When it is sent:** only when Assist, an automation, or you use one of the
  entities. Apart from that, the integration only retrieves the lists of
  available models and voices.
- **What it costs:** Mistral bills usage according to
  [its price list](https://mistral.ai/pricing). Lower **Max tokens** to limit
  the cost of a single response.

Review Mistral's terms before you use the integration with sensitive data.

## Known limitations

- Which models you can choose depends on your Mistral account and region.
- Images and other attachments are not supported in AI tasks.
- Realtime speech models are not supported.

## Troubleshooting

### The API key is rejected

Create a new key in the Mistral console and enter it when Home Assistant asks
you to reauthenticate. Do not delete the integration; your agents, tasks, and
voices stay as they are. You can also change the key or region at any time by
reconfiguring the account from its three-dot menu.

### A model is no longer available

Mistral retires models from time to time. Home Assistant then shows a message
under **Settings › Repairs**, with the successor if Mistral names one.
Reconfigure the affected item and choose another model.

### The agent does not control my devices

Check that **Home Assistant LLM API** is not set to **None** for the agent and
that the devices are exposed to Assist. If the option is missing, the selected
model cannot control devices; choose a different one.

### Report a problem

Please [open an issue](https://github.com/ignazhabibi/ha-mistral-connector/issues)
and describe what you did and what happened. Debug logs help to find the cause.
To enable them, add this to your `configuration.yaml` and restart Home
Assistant:

```yaml
logger:
  default: warning
  logs:
    custom_components.mistral_connector: debug
```

The integration does not log your API key, prompts, responses, or audio. Still,
check logs for personal information before you share them, and remove these
lines when you are done.

## Removing the integration

1. Delete the entry under **Settings › Devices & services**. This also removes
   all of its agents, tasks, and voices.
2. Uninstall the integration in the Marketplace, or delete the folder
   `custom_components/mistral_connector` if you installed it manually.
3. Restart Home Assistant.
4. Delete the API key in the Mistral console if you no longer need it.

## Contributing

Want to help improve the integration? See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT License, see [LICENSE](LICENSE).
