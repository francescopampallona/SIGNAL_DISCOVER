from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import Mock

import numpy as np

from signal_discover.gui import Application


class DigitalGuiTests(unittest.TestCase):
    def test_received_services_busy_state_bounded_frames_and_large_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            try:
                app = Application(demo=True, settings_path=path)
            except tk.TclError as exc:
                self.skipTest(str(exc))
            app.withdraw()
            try:
                panel = app.digital_panel
                self.assertIn("Radio e TV digitali", app.notebook.tab(panel, "text"))
                panel.update_result(dict(key="dab-test", channel="7C", frequency_hz=192352000,
                    system="DAB+", name="", expected="Rai", message="Nessun aggancio", services=[]))
                self.assertEqual(str(panel.receive_button["state"]), "disabled")
                self.assertEqual(panel.table.item("dab-test", "values")[3], "—")
                service = {"id": "0x1234", "label": "Nome ricevuto", "kind": "audio"}
                panel.update_result(dict(key="dab-test", channel="7C", frequency_hz=192352000,
                    system="DAB+", name="Multiplex ricevuto", message="1 programma", services=[service],
                    detail="diagnostica\n" * 1000))
                self.assertEqual(str(panel.receive_button["state"]), "normal")
                self.assertIn("Nome ricevuto", panel.service.get())
                self.assertEqual(panel.details_text["height"], 3)
                self.assertLessEqual(len(panel.details_text.get("1.0", "end")), 13000)
                panel._receive = Mock()
                panel._request_receive()
                self.assertEqual(panel._receive.call_args.args[1], service)
                app.busy = "digital_receive"
                app._busy_controls(True)
                self.assertEqual(str(app.scan_button["state"]), "disabled")
                self.assertEqual(str(panel.receive_button["state"]), "disabled")
                self.assertEqual(str(panel.stop_button["state"]), "normal")
                panel._request_receive()
                self.assertEqual(panel._receive.call_count, 1)
                for index in range(100):
                    app._digital_frame(np.full((10, 10, 3), index, np.uint8))
                self.assertEqual(app.digital_frames.qsize(), 1)
                self.assertEqual(int(app.digital_frames.get()[0, 0, 0]), 99)
                app.busy = "discovery"
                app._busy_controls(True)
                self.assertEqual(str(panel.stop_button["state"]), "disabled")
                self.assertFalse(path.exists())
                app.busy = None
                app._launch = Mock()
                app._receive_digital(dict(demo=False, services=[service]), service)
                app._launch.assert_not_called()
                self.assertIn("modalità", panel.status.get())
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
