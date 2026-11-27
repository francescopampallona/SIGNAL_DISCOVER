"""Preview widgets with a withdrawn Tk root and no real audio or dialogs."""
from pathlib import Path
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from signal_discover.audio_content import AudioPreview
from signal_discover.content import ContentResult
from signal_discover.content_view import ContentPanel
from signal_discover.text_content import TextMessage
from signal_discover.video_content import VideoPreview


def audio_preview():
    return AudioPreview(np.zeros(480, dtype=np.float32), 48000, "AM", "media", ["Audio di prova"], {})


def video_preview():
    row = np.linspace(0, 255, 320).astype(np.uint8)
    frames = [np.tile(np.roll(row, offset), (288, 1)) for offset in (0, 40, 80)]
    return VideoPreview(frames, 50., "625/50", "media", ["Campi B/N di prova"], {})


class ContentPanelTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Display Tk non disponibile: {exc}")
        self.root.withdraw()
        self.root.geometry("560x280")
        self.addCleanup(self.root.destroy)
        self.errors = []
        self.root.report_callback_exception = lambda *args: self.errors.append(args)
        self.player = Mock()
        player_patch = patch("signal_discover.content_view.AudioPlayer", return_value=self.player)
        player_patch.start()
        self.addCleanup(player_patch.stop)
        dialog_patch = patch("signal_discover.content_view.filedialog.asksaveasfilename", return_value="")
        self.dialog = dialog_patch.start()
        self.addCleanup(dialog_patch.stop)
        error_patch = patch("signal_discover.content_view.messagebox.showerror")
        self.error_dialog = error_patch.start()
        self.addCleanup(error_patch.stop)
        self.retry = Mock()
        self.start_live = Mock()
        self.stop_live = Mock()
        self.on_volume = Mock()
        self.panel = ContentPanel(self.root, self.retry, start_live=self.start_live,
                                  stop_live=self.stop_live, on_volume=self.on_volume)
        self.panel.pack(fill="both", expand=True)
        self.root.update_idletasks()

    def assert_enabled(self, button, enabled):
        self.assertEqual(str(button.cget("state")), "normal" if enabled else "disabled")

    def test_controls_follow_available_content_and_retry_state(self):
        panel = self.panel
        media = (panel.audio_button, panel.wav_button, panel.text_button, panel.video_button, panel.gif_button)
        for button in (*media, panel.retry_button, panel.stop_button):
            self.assert_enabled(button, False)
        panel.show(ContentResult(100e6))
        self.assertIn("non determinabile", panel.status.get())
        for button in media:
            self.assert_enabled(button, False)
        self.assert_enabled(panel.retry_button, True)
        panel.retry_button.invoke()
        self.retry.assert_called_once_with()
        panel.reset("In attesa", allow_retry=False)
        self.assert_enabled(panel.retry_button, False)
        panel.retry_button.invoke()
        self.retry.assert_called_once()

    def test_live_controls_follow_coordinator_states_without_preview(self):
        panel = self.panel
        self.assert_enabled(panel.live_start_button, False)
        self.assert_enabled(panel.live_stop_button, False)
        panel.set_live_available(True, "FM larga · 100.1 MHz")
        self.assertIn("FM larga", panel.live_mode.get())
        self.assert_enabled(panel.live_start_button, True)
        self.assertIsNone(panel.result)
        panel.live_start_button.invoke()
        self.start_live.assert_called_once_with()
        self.assertEqual(panel.live_state, "pending")
        self.assert_enabled(panel.live_start_button, False)
        self.assert_enabled(panel.live_stop_button, True)
        panel.live_start_button.invoke()
        self.start_live.assert_called_once()
        panel.set_live_state("playing", "Ricezione continua")
        self.assertEqual(panel.live_status.get(), "Ricezione continua")
        panel.live_stop_button.invoke()
        self.stop_live.assert_called_once_with()
        self.assertEqual(panel.live_state, "stopping")
        self.assert_enabled(panel.live_start_button, False)
        self.assert_enabled(panel.live_stop_button, False)
        panel.set_live_state("idle")
        self.assert_enabled(panel.live_start_button, True)
        panel.set_live_available(False)
        self.assert_enabled(panel.live_start_button, False)

    def test_live_state_survives_preview_reset_and_disables_local_playback(self):
        panel = self.panel
        preview = ContentResult(100e6, audio=audio_preview(), video=video_preview())
        panel.show(preview)
        panel.play_video()
        timer = panel.video_timer
        panel.set_live_available(True, "FM")
        panel.set_live_state("playing", "Audio live")
        self.assertIsNone(panel.video_timer)
        self.assertNotIn(timer, self.root.tk.call("after", "info"))
        self.assert_enabled(panel.audio_button, False)
        self.assert_enabled(panel.video_button, False)
        self.assert_enabled(panel.wav_button, True)
        self.assert_enabled(panel.gif_button, True)
        panel.play_audio()
        panel.play_video()
        self.player.play.assert_not_called()
        self.assertIsNone(panel.video_timer)
        panel.reset("Cambio dettaglio", allow_retry=False)
        self.assertEqual(panel.live_state, "playing")
        self.assertEqual(panel.live_status.get(), "Audio live")
        self.assertEqual(panel.live_mode.get(), "Modalità: FM")
        self.assert_enabled(panel.live_stop_button, True)
        panel.show(preview)
        self.assertEqual(panel.live_state, "playing")
        self.assert_enabled(panel.audio_button, False)
        self.assert_enabled(panel.video_button, False)
        self.stop_live.assert_not_called()
        panel.set_live_available(False)
        self.assert_enabled(panel.live_stop_button, True)
        panel.set_live_state("idle")
        self.assert_enabled(panel.audio_button, True)
        self.assert_enabled(panel.video_button, True)
        self.stop_live.assert_not_called()

    def test_live_error_is_visible_and_allows_retry(self):
        self.panel.set_live_available(True, "AM")
        self.start_live.side_effect = RuntimeError("Ricevitore disconnesso")
        self.panel.live_start_button.invoke()
        self.assertEqual(self.panel.live_state, "error")
        self.assertIn("Ricevitore disconnesso", self.panel.live_status.get())
        self.assert_enabled(self.panel.live_start_button, True)
        self.assert_enabled(self.panel.live_stop_button, False)
        with self.assertRaises(ValueError):
            self.panel.set_live_state("invalid")
        self.assertEqual(self.errors, [])

    def test_volume_callback_is_normalized_and_preview_uses_current_value(self):
        self.on_volume.assert_not_called()
        self.panel.volume.set(35.)
        self.on_volume.assert_called_once_with(.35)
        audio = audio_preview()
        self.panel.show(ContentResult(100e6, audio=audio))
        self.panel.play_audio()
        self.player.play.assert_called_once_with(audio, volume=.35)
        self.panel.volume.set(150.)
        self.on_volume.assert_called_with(1.)
        self.panel.volume.set(-1.)
        self.on_volume.assert_called_with(0.)

    def test_legacy_constructor_has_no_live_callbacks(self):
        panel = ContentPanel(self.root, self.retry)
        panel.set_live_available(True, "FM")
        self.assert_enabled(panel.live_start_button, False)
        self.assert_enabled(panel.live_stop_button, False)
        panel.volume.set(40.)
        panel.destroy()
        self.assertEqual(self.errors, [])

    def test_radio_metadata_waits_only_during_wide_fm_live(self):
        panel = self.panel
        self.assertEqual(panel.station_name.get(), "Nome stazione: —")
        self.assertEqual(panel.radio_text.get("1.0", "end-1c"), "RadioText: —")
        panel.set_live_available(True, "FM larga")
        self.assertEqual(panel.station_name.get(), "Nome stazione: —")
        panel.set_live_state("pending")
        self.assertEqual(panel.station_name.get(), "Nome stazione: in attesa RDS")
        self.assertEqual(panel.radio_text.get("1.0", "end-1c"), "RadioText: in attesa RDS")
        self.assertEqual(panel.stereo_status.get(), "Mono · pilota non agganciato")
        panel.set_live_state("idle")
        panel.set_live_available(True, "AM")
        panel.set_live_state("playing")
        self.assertEqual(panel.station_name.get(), "Nome stazione: —")
        self.assertEqual(panel.stereo_status.get(), "Stereo/mono: —")

    def test_rds_strings_are_readonly_literal_data_and_pi_is_formatted(self):
        panel = self.panel
        panel.set_live_available(True, "FM larga")
        panel.set_live_state("playing")
        station = "[set injected 1] $station"
        text = 'Città e musica; [set injected 2] $variable \\ path\nSeconda riga'
        metadata = dict(stereo_locked=True, stereo_blend=.6, pilot_snr_db=18.75,
                        rds=dict(station_name=station, radio_text=text, pi=0x52A1, synced=True, groups=14))
        panel.set_radio_metadata(metadata)
        self.assertEqual(panel.station_name.get(), "Nome stazione: " + station)
        self.assertEqual(panel.radio_text.get("1.0", "end-1c"), "RadioText: " + text)
        self.assertEqual(panel.radio_pi.get(), "PI: 52A1")
        self.assertEqual(panel.stereo_status.get(), "Stereo")
        self.assertEqual(panel.pilot_status.get(), "Pilota: 18.8 dB")
        self.assertEqual(str(panel.radio_text.cget("state")), "disabled")
        self.assertEqual(self.root.tk.call("info", "exists", "injected"), 0)
        metadata["rds"]["station_name"] = "Mutated outside the view"
        panel.set_live_state("playing")
        self.assertEqual(panel.station_name.get(), "Nome stazione: " + station)
        panel.radio_text.insert("end", "user edit")
        self.assertEqual(panel.radio_text.get("1.0", "end-1c"), "RadioText: " + text)

    def test_radio_metadata_survives_content_updates_and_stop_marks_last_received(self):
        panel = self.panel
        panel.set_live_available(True, "FM larga")
        panel.set_live_state("playing")
        panel.set_radio_metadata(dict(stereo_locked=True, stereo_blend=1.,
                                      rds=dict(station_name="RADIO 1", radio_text="Titolo ricevuto", pi="0x1234")))
        panel.reset()
        panel.show(ContentResult(100e6, audio=audio_preview()))
        self.assertEqual(panel.station_name.get(), "Nome stazione: RADIO 1")
        self.assertEqual(panel.radio_text.get("1.0", "end-1c"), "RadioText: Titolo ricevuto")
        self.assertEqual(panel.radio_pi.get(), "PI: 1234")
        self.assertEqual(panel.stereo_status.get(), "Stereo")
        panel.set_live_state("idle")
        self.assertEqual(panel.radio_metadata_status.get(), "Ultimi dati ricevuti")
        self.assertEqual(panel.station_name.get(), "Nome stazione: RADIO 1")
        self.stop_live.assert_not_called()

    def test_empty_current_rds_and_clear_remove_old_station_text_and_pi(self):
        panel = self.panel
        panel.set_live_available(True, "FM larga")
        panel.set_live_state("playing")
        panel.set_radio_metadata(dict(stereo_locked=True, stereo_blend=1., pilot_snr_db=20.,
                                      rds=dict(station_name="OLD", radio_text="Old message", pi="1111")))
        panel.set_radio_metadata(dict(stereo_locked=False, stereo_blend=0.,
                                      rds=dict(station_name="", radio_text="", pi="2222", synced=True)))
        self.assertEqual(panel.station_name.get(), "Nome stazione: in attesa RDS")
        self.assertEqual(panel.radio_text.get("1.0", "end-1c"), "RadioText: in attesa RDS")
        self.assertEqual(panel.radio_pi.get(), "PI: 2222")
        self.assertEqual(panel.stereo_status.get(), "Mono · pilota non agganciato")
        panel.clear_radio_metadata()
        self.assertEqual(panel.radio_pi.get(), "PI: —")
        self.assertEqual(panel.pilot_status.get(), "")
        self.assertEqual(panel.station_name.get(), "Nome stazione: in attesa RDS")
        panel.set_live_state("idle")
        panel.clear_radio_metadata()
        self.assertEqual(panel.station_name.get(), "Nome stazione: —")
        self.assertEqual(panel.radio_text.get("1.0", "end-1c"), "RadioText: —")
        self.assertEqual(panel.radio_metadata_status.get(), "Dati radio")

    def test_stereo_requires_both_pilot_lock_and_nonzero_blend(self):
        self.panel.set_live_available(True, "FM larga")
        self.panel.set_live_state("playing")
        for locked, blend in ((False, 1.), (True, 0.), (True, float("nan")), (True, None)):
            with self.subTest(locked=locked, blend=blend):
                self.panel.set_radio_metadata(dict(stereo_locked=locked, stereo_blend=blend))
                self.assertEqual(self.panel.stereo_status.get(), "Mono · pilota non agganciato")
        self.panel.set_radio_metadata(dict(stereo_locked=True, stereo_blend=.01))
        self.assertEqual(self.panel.stereo_status.get(), "Stereo")

    def test_radiotext_scrollbar_and_wheel_only_scroll_text(self):
        panel = self.panel
        panel.set_live_available(True, "FM larga")
        panel.set_live_state("playing")
        text = "\n".join(f"Riga {index}: messaggio ricevuto" for index in range(20))
        panel.set_radio_metadata(dict(rds=dict(radio_text=text)))
        self.root.update_idletasks()
        panel.radio_text.count("1.0", "end", "update", "displaylines")
        self.assertEqual(panel.radio_text_scrollbar.winfo_manager(), "pack")
        self.assertEqual(int(panel.radio_text.cget("height")), 3)
        outer_position = panel.canvas.yview()
        panel.radio_text.event_generate("<MouseWheel>", delta=-120)
        self.root.update()
        self.assertGreater(panel.radio_text.yview()[0], 0.)
        self.assertEqual(panel.canvas.yview(), outer_position)
        # Repeating an unchanged snapshot must not reset the user's scroll.
        position = panel.radio_text.yview()
        panel.set_radio_metadata(dict(rds=dict(radio_text=text)))
        self.assertEqual(panel.radio_text.yview(), position)

    def test_audio_requires_explicit_play_and_uses_volume(self):
        audio = audio_preview()
        self.panel.show(ContentResult(100e6, audio=audio, demo=True))
        self.player.play.assert_not_called()
        self.assert_enabled(self.panel.audio_button, True)
        self.assert_enabled(self.panel.wav_button, True)
        self.assert_enabled(self.panel.text_button, False)
        self.assertIn("DEMO", self.panel.status.get())
        self.panel.audio_button.invoke()
        self.player.play.assert_called_once_with(audio, volume=.25)
        self.assert_enabled(self.panel.stop_button, True)
        self.panel.stop_button.invoke()
        self.assert_enabled(self.panel.stop_button, False)
        self.player.play.side_effect = RuntimeError("Dispositivo audio non disponibile")
        self.panel.play_audio()
        self.error_dialog.assert_called_once()
        self.assert_enabled(self.panel.stop_button, False)

    def test_text_renders_addresses_and_exports_utf8(self):
        message = TextMessage("AX.25", "TEST-1", "APRS", "Messaggio di prova: città")
        self.panel.show(ContentResult(144.8e6, messages=[message], captured_at="2026-11-27T12:00:00+00:00", duration_s=2.))
        text = self.panel.transcript.get("1.0", "end-1c")
        self.assertIn("[AX.25] TEST-1 → APRS", text)
        self.assertIn(message.text, text)
        self.assertEqual(self.panel.transcript_frame.winfo_manager(), "pack")
        self.assert_enabled(self.panel.text_button, True)
        self.assertEqual(str(self.panel.transcript.cget("state")), "disabled")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "messaggi.txt"
            self.dialog.return_value = str(path)
            self.panel.save_text()
            self.assertEqual(path.read_text(encoding="utf-8"), text + "\n")
        self.panel.reset()
        self.assertEqual(self.panel.transcript.get("1.0", "end-1c"), "")
        self.assertEqual(self.panel.transcript_frame.winfo_manager(), "")

    def test_video_display_and_gif_share_four_by_three_aspect(self):
        self.panel.show(ContentResult(500e6, video=video_preview()))
        self.assertEqual((self.panel.video_image.width(), self.panel.video_image.height()), (400, 300))
        self.assert_enabled(self.panel.video_button, True)
        self.assert_enabled(self.panel.gif_button, True)
        self.assert_enabled(self.panel.audio_button, False)
        self.assertIsNone(self.panel.video_timer, "Opening the detail must not start playback")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "video.gif"
            self.dialog.return_value = str(path)
            self.panel.save_video()
            with Image.open(path) as exported:
                self.assertEqual(exported.size, (400, 300))
                self.assertEqual(exported.n_frames, 3)
                self.assertEqual(exported.info["duration"], 20)
                first = np.asarray(exported.convert("L")).copy()
                exported.seek(1)
                self.assertGreater(np.mean(np.abs(np.asarray(exported.convert("L")).astype(float) - first)), 20)

    def test_ntsc_gif_preserves_total_playback_duration(self):
        video = video_preview()
        video.frame_rate = 60000 / 1001
        self.panel.show(ContentResult(500e6, video=video))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ntsc.gif"
            self.dialog.return_value = str(path)
            self.panel.save_video()
            durations = []
            with Image.open(path) as exported:
                for index in range(exported.n_frames):
                    exported.seek(index)
                    durations.append(exported.info["duration"])
            self.assertLess(abs(sum(durations) - 1000 * len(video.frames) / video.frame_rate), 5)

    def test_video_finishes_and_reset_cancels_pending_animation(self):
        self.panel.show(ContentResult(500e6, video=video_preview()))
        self.panel.play_video()
        self.assertIsNotNone(self.panel.video_timer)
        timer = self.panel.video_timer
        self.panel.reset("Analisi interrotta.", allow_retry=False)
        self.assertIsNone(self.panel.video_timer)
        self.assertNotIn(timer, self.root.tk.call("after", "info"))
        self.assertIsNone(self.panel.video_image)
        self.assertIsNone(self.panel.result)
        self.assertEqual(self.panel.video_label.winfo_manager(), "")
        self.panel.show(ContentResult(500e6, video=video_preview()))
        self.panel.play_video()
        deadline = time.monotonic() + 1
        while self.panel.video_timer is not None and time.monotonic() < deadline:
            self.root.update()
            time.sleep(.005)
        self.assertIsNone(self.panel.video_timer)
        self.assertEqual(self.panel.video_index, 3)
        self.assert_enabled(self.panel.stop_button, False)
        self.assertEqual(self.errors, [])

    def test_replacing_result_stops_audio_and_removes_old_media(self):
        self.panel.show(ContentResult(100e6, audio=audio_preview()))
        self.panel.play_audio()
        stopped = self.player.stop.call_count
        self.panel.show(ContentResult(100e6, cancelled=True))
        self.assertGreater(self.player.stop.call_count, stopped)
        self.assertIn("interrotta", self.panel.status.get())
        self.assert_enabled(self.panel.audio_button, False)
        self.assert_enabled(self.panel.retry_button, True)
        self.panel.show(ContentResult(100e6, error="HackRF disconnesso"))
        self.assertIn("HackRF disconnesso", self.panel.notes.get("1.0", "end"))
        self.assert_enabled(self.panel.audio_button, False)

    def test_save_cancel_does_not_write_and_wav_export_preserves_volume(self):
        audio = audio_preview()
        self.panel.show(ContentResult(100e6, audio=audio))
        with patch("signal_discover.content_view.write_wav") as writer:
            self.panel.save_audio()
            writer.assert_not_called()
            self.dialog.return_value = "mock-preview.wav"
            self.panel.volume.set(5)
            self.panel.save_audio()
            writer.assert_called_once_with("mock-preview.wav", audio, volume=1.)
        self.error_dialog.assert_not_called()

    def test_short_viewport_can_scroll_to_complete_video(self):
        self.panel.show(ContentResult(500e6, video=video_preview()))
        self.root.update_idletasks()
        self.panel._viewport_configured(Mock(width=520))
        self.root.update_idletasks()
        bounds = self.panel.canvas.bbox("all")
        self.assertGreater(bounds[3], 450)
        self.assertLess(self.panel.canvas.winfo_height(), bounds[3])
        self.panel.canvas.yview_moveto(1)
        self.assertGreater(self.panel.canvas.yview()[0], 0)
        self.assertAlmostEqual(self.panel.canvas.yview()[1], 1., places=2)
        self.panel.reset()
        self.assertEqual(self.panel.canvas.yview()[0], 0.)

    def test_notes_have_local_scrollbar_and_mousewheel_keeps_outer_position(self):
        notes = [f"Nota {index}: dettaglio tecnico ricevuto." for index in range(25)]
        self.panel.show(ContentResult(500e6, video=video_preview(), notes=notes))
        self.root.update_idletasks()
        self.assertEqual(self.panel.notes_scrollbar.winfo_manager(), "pack")
        self.assertLess(self.panel.notes_scrollbar.get()[1], 1.)
        self.panel.canvas.yview_moveto(.2)
        self.panel.notes.yview_moveto(0)
        self.root.update_idletasks()
        outer_position = self.panel.canvas.yview()
        self.panel.notes.event_generate("<MouseWheel>", delta=-120)
        self.root.update()
        self.assertGreater(self.panel.notes.yview()[0], 0.)
        self.assertEqual(self.panel.canvas.yview(), outer_position)
        # A withdrawn Text computes wrapped-line metrics lazily. Force those
        # metrics before asserting the final scrollbar fraction.
        self.panel.notes.count("1.0", "end", "update", "displaylines")
        command = self.panel.notes_scrollbar.cget("command")
        self.root.tk.call(command, "moveto", 1.)
        self.root.update_idletasks()
        self.assertAlmostEqual(self.panel.notes.yview()[1], 1., places=2)
        self.assertEqual(self.panel.canvas.yview(), outer_position)

    def test_destroy_closes_player_and_cancels_timer_once(self):
        self.panel.show(ContentResult(500e6, video=video_preview()))
        self.panel.play_video()
        timer = self.panel.video_timer
        self.panel.destroy()
        self.player.close.assert_called_once_with()
        self.assertNotIn(timer, self.root.tk.call("after", "info"))
        self.root.update()
        self.assertEqual(self.errors, [])
        self.panel.close()
        self.player.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
