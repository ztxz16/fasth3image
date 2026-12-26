"""CLI validation without a checkpoint or GPU. Also works against installed binaries."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SERVER, GENERATE = (Path(arg).resolve() for arg in sys.argv[1:])


class CommandLineTest(unittest.TestCase):
    def invoke(self, executable, *args):
        return subprocess.run([executable, *args], env=dict(os.environ, CUDA_VISIBLE_DEVICES=''),
                              text=True, capture_output=True, timeout=5)

    def test_help_names(self):
        for program in (SERVER, GENERATE):
            for flag in ('--help', '-h'):
                with self.subTest(program=program.name, flag=flag):
                    result = self.invoke(program, flag)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(program.name + ' ', result.stdout)

    def test_invalid_numbers(self):
        for program, option, value in [
            (SERVER, '--port', '8009abc'), (SERVER, '--port', ''),
            (SERVER, '--port', '65536'), (SERVER, '--port', '0'),
            (GENERATE, '--width', '256px'), (GENERATE, '--height', '-100'),
            (GENERATE, '--seed', '-1'), (GENERATE, '--seed', '18446744073709551616')
        ]:
            with self.subTest(option=option, value=value):
                result = self.invoke(program, option, value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(option.lstrip('-'), result.stderr)

    def test_key_files(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'key'
            for value in (b'', b'\n', b'x\ny', b'x\x00', b'x' * 4097):
                path.write_bytes(value)
                result = self.invoke(SERVER, '--api-key-file', path, '--help')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('API key', result.stderr)
            path.write_bytes(b'x' * 4096 + b'\r\n')
            self.assertEqual(self.invoke(SERVER, '--api-key-file', path, '--help').returncode, 0)
            self.assertNotEqual(self.invoke(SERVER, '--api-key-file', path,
                                            '--api-key', 'second', '--help').returncode, 0)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]])
