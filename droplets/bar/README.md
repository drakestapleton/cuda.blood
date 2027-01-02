<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2027 Drake Stapleton <drake@aienos.com> -->

# Floating bar for the Mac

A small bar that floats over your windows. Press **Talk** or type what you want, and it works the app in front of you. The listening and the thinking happen on your own DGX Spark.

![The floating bar after finishing a spoken request](shot.webp)

## Start it

You need an Apple Silicon Mac, a Spark serving a model as [Serve it](../../README.md#serve-it) shows, SSH from the Mac to the Spark, the Omega compiler, and this repository on both machines.

1. On the Spark, run `OMC=/path/to/omega-mv/seed/out/omc sh droplets/bar/build.sh`.
2. On the Mac, run `OMC=/path/to/omc ./droplets/bar/start.sh`.

`start.sh` expects the SSH name `spark` and the repository in `workspace/cuda.blood` there. Change them with `DROPLETS_HOST` and `DROPLETS_DIR`. Closing the bar also stops its half on the Spark.

To try it without touching your own apps, add `--practice`. A practice window opens and the bar works only there.

For real apps, allow the terminal you start it from under **System Settings, Privacy & Security, Accessibility**. **Screen Recording** is needed only when an app does not name its controls. The Mac asks about the microphone the first time you press **Talk**.

Speech needs the Whisper tiny.en files `model.safetensors` and `vocab.json` from [openai/whisper-tiny.en](https://huggingface.co/openai/whisper-tiny.en) in `~/.local/share/omega-voice/whisper` on the Spark. Without them you can still type.

## Use it

- Press **Talk** and speak. Recording ends when you pause, or when you press **Done**.
- Or type a request and press Return.
- Before a step that sounds like sending, buying or deleting, the bar asks. Answer **Yes** or **No**, or say it.
- Click, scroll or press a key while it works to take over. **Carry on** hands the task back.
- **Stop**, or saying "stop", ends the task.
- A plain question gets a spoken answer. Add `--quiet` to silence replies.

## What was checked

Run on 2027-01-02 (UTC) with an Apple Silicon Mac on macOS 26.6.2 connected over SSH to one DGX Spark. Built with Omega 2.1.7. The model was Qwen 4 35B-A3B in NVFP4 through `qwen4-35b-nvrm`.

| Check | Result |
| --- | --- |
| Recorded spoken request: switch the lamp on, write a note, save it | PASS, about 19 seconds from start to finish |
| The same kind of request, typed | PASS, about 11 seconds |
| Write, save and delete a note | PASS, waited for a yes and then finished |
| Take over after one step, then carry on | PASS, with the takeover simulated |
| Answer a plain question | PASS |
| [test_brain.py](test/test_brain.py) with a scripted model | PASS, 47 checks |
| [test_bar.py](test/test_bar.py) on the Mac with a scripted Spark | PASS, 20 checks |
| Working in other Mac apps | NOT_RUN, the test session had no Accessibility permission |
| Live microphone and spoken replies | NOT_RUN, the test used a recording and stayed silent |
| Takeover from a real mouse or keyboard | NOT_RUN |
| Screenshot fallback with the real model | NOT_RUN |

Every task above ran in the built-in practice window, which uses real Mac controls read the same way as other apps. These are single runs. In an earlier run the model repeated a finished task until it was stopped. The bar now stops after the third identical proposal in a row.

## Limits

- The bar works in the front window of the app you were using. It reads up to 250 controls.
- The check for risky steps looks for words in the task and in the name of the control. It can miss a risky step and can stop a harmless one. One yes covers the few steps planned with it.
- Text in a window can try to mislead the model. Watch what it does on pages you do not trust.
- Password fields are skipped. Terminals, password managers and a few system tools cannot be opened by name. If one is already in front, the bar can still work in it.
- Typing into a one-line field replaces what is there. In a longer text area it adds at the cursor.
- Speech recognition is English only. A task pauses after 15 rounds.
- Recordings go to the Spark and are deleted once read.

## Inside

`brain.om` runs on the Spark. It asks the model, checks each proposed step against the list of controls, and decides when to ask you. It shares the risky-word check and network code with [Droplets](../README.md). `mac/` is the Mac app: `axs.om` reads and works controls through macOS Accessibility, `ui.om` draws the bar, and `main.om` runs the task.

`mac/noca_ffi.om` and `mac/noca_mac.om` come unchanged from [Omega-NOCA](https://github.com/drakestapleton/omega-mv/tree/e4e15ba24881cdf970311da7f6743a9034e3c571/apps/omega-noca) and provide screenshots, clicks and keys. `voice/` is the speech reader from [omega-diffusion](https://github.com/drakestapleton/omega-mv/tree/e4e15ba24881cdf970311da7f6743a9034e3c571/apps/omega-diffusion/voice). Replies use the voice built into macOS. `ssh` connects the two machines.

```sh
python3 droplets/bar/test/test_brain.py   # on the Spark
python3 droplets/bar/test/test_bar.py     # on the Mac
```
