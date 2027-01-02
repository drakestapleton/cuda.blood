<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2027 Drake Stapleton <drake@aienos.com> -->

# Droplets

Say what you want done, and a droplet does it on a screen of its own. It looks at the screen, clicks and types, then looks again. The model that does the thinking runs on your own machine.

![The Droplets window](shot.webp)

For a floating voice assistant on a Mac, see [the bar](bar/README.md).

## Start it

You need Linux on 64-bit Arm, `Xvfb`, Chrome or Chromium, the Omega compiler, and a model that can read pictures served on this machine. [Serve it](../README.md#serve-it) shows how to start Qwen 4 35B-A3B.

```sh
OMC=/path/to/omega-mv/seed/out/omc ./droplets/start.sh
```

Open the address it prints. Each start makes a new key, which is the part after `#`. Press Ctrl+C to close everything.

## Use it

- Type a task and press **Do it**. Start with a name, as in `red, turn the lamp on`, to send it to another droplet.
- Click, scroll or type on the screen to take over. **Carry on** hands the task back.
- Before a step that sounds like sending, buying or deleting, the droplet waits for your yes. **Ask me before every step** makes it wait every time.
- **Stop all** ends every task.

## Add your own apps

Write one `name=command` per line and point `DROPLETS_APPS` at the file. The first app opens at the start. Opening another app replaces the one on that screen.

```sh
notes=exec my-notes-app
```

Apps run as you, with your files. List only apps you are willing to let the model operate.

## Add another machine

Run Droplets on the second machine and bring its port to the first through an SSH tunnel on the same port number. Then start the first one with `--peer NAME:PORT:KEY`. The first screen of the second machine joins the window.

```sh
ssh -N -L 18701:127.0.0.1:18701 other-machine &
./droplets/start.sh --peer attic:18701:KEY_FROM_OTHER_MACHINE
```

## Drive it from another app

Chat apps that accept an OpenAI-style address can use `http://127.0.0.1:18700/v1`, model `droplets`, and the key as the API key. The reply comes when the task ends. An app can start a task this way, and a step that needs a yes still waits for you in the window.

Scripts send the key in an `X-Key` header:

| Request | Does |
| --- | --- |
| `GET /api/state` | Every droplet, its state and its steps |
| `GET /api/frame?d=0&s=2` | The screen as PNG. `s` is 1, 2 or 4 |
| `POST /api/goal?d=0` | Start the task in the plain text body |
| `POST /api/hand?d=0` | Do one step yourself, such as `click 500 500`, `keys hello`, `key ctrl+a`, `scroll down` or `open notepad` |
| `POST /api/hold`, `/api/resume`, `/api/stop`, `/api/allow` | The buttons. Add `?d=0` |
| `POST /api/care?d=0&on=1` | Ask before every step |

Positions go from 0 to 1000 across and down.

## What was checked

Run on 2027-01-02 (UTC) on one DGX Spark, built with Omega 2.1.7, using Qwen 4 35B-A3B in NVFP4 through `qwen4-35b-nvrm`.

| Check | Result |
| --- | --- |
| Turn the lamp on, add a note, open the notepad and write in it | PASS, each finished |
| Delete all the notes | PASS, waited for a yes and then finished |
| Take over by clicking, carry on, stop all | PASS in Chrome |
| Time for one look at the screen | About 12 seconds |
| Two tasks at once, the lamp and the note | 70 seconds for both |
| [test_droplets.py](test/test_droplets.py) with a scripted model | PASS, 35 checks |
| A second Droplets joined as a peer on the same machine | PASS in that test |
| A second physical machine | NOT_RUN |
| Longer tasks on real websites | NOT_RUN |

These are single runs on simple pages. The model sometimes takes one step per look, and in earlier tries it repeated a step or typed extra words.

## Limits

- Droplets see and click only the screens they open. An app on the list still runs with your own access.
- The check for risky steps looks for words in the task and in the model's description of the step. It can miss a risky step and can stop a harmless one.
- The model serves one droplet at a time, so several busy droplets take turns.
- Typing covers plain English keyboard characters.
- Up to eight droplets, each screen 1024 by 640. A task pauses after 15 looks at the screen.
- Text on a web page can try to mislead the model. Use **Ask me before every step** on pages you do not trust.

## Inside

The server is Omegese, built into one program of about 100 KB. `src/` holds screen capture and PNG writing, input, the HTTP client and server, and the loop that asks the model. `seats/` is a trimmed copy of the X11 code from [omega-seats](https://github.com/drakestapleton/omega-mv/tree/9c49568833bbe7c78b5287ddf66434d89878ebd3/research/omega-seats). The page in `web/` is HTML, CSS and JavaScript. `Xvfb` and Chrome are outside programs that run on the host.

```sh
sh droplets/build.sh
python3 droplets/test/test_droplets.py   # uses a scripted stand-in for the model
```
