"""
Tests for data I/O utility module.
"""

import json
import os
import tempfile
import unittest

import numpy as np


class TestLoadCSV(unittest.TestCase):
    """Tests for load_csv function."""

    def setUp(self):
        """Create temporary directory for test files."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_csv_with_sample_rate(self):
        """Test loading CSV with sample rate specified."""
        from shock_pulse_analysis.utils.data_io import load_csv

        # Create test CSV file
        filepath = os.path.join(self.temp_dir, "test_signal.csv")
        signal_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        np.savetxt(filepath, signal_data, delimiter=",")

        signal, fs, time = load_csv(filepath, sample_rate=1000.0)

        np.testing.assert_array_almost_equal(signal, signal_data)
        self.assertEqual(fs, 1000.0)
        self.assertIsNone(time)

    def test_load_csv_with_time_column(self):
        """Test loading CSV with time and signal columns."""
        from shock_pulse_analysis.utils.data_io import load_csv

        # Create test CSV with header
        filepath = os.path.join(self.temp_dir, "test_with_header.csv")
        with open(filepath, "w") as f:
            f.write("Time,Acceleration\n")
            f.write("0.0,1.0\n")
            f.write("0.001,2.0\n")
            f.write("0.002,3.0\n")
            f.write("0.003,4.0\n")

        signal, fs, time = load_csv(
            filepath, time_column="Time", signal_column="Acceleration"
        )

        np.testing.assert_array_almost_equal(signal, [1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(fs, 1000.0, places=1)  # Computed from time
        np.testing.assert_array_almost_equal(time, [0.0, 0.001, 0.002, 0.003])

    def test_load_csv_file_not_found(self):
        """Test that FileNotFoundError raised for missing file."""
        from shock_pulse_analysis.utils.data_io import load_csv

        with self.assertRaises(FileNotFoundError):
            load_csv("/nonexistent/path/file.csv", sample_rate=1000.0)

    def test_load_csv_with_skip_rows(self):
        """Test loading CSV with header rows to skip."""
        from shock_pulse_analysis.utils.data_io import load_csv

        filepath = os.path.join(self.temp_dir, "test_skip.csv")
        with open(filepath, "w") as f:
            f.write("# Comment line 1\n")
            f.write("# Comment line 2\n")
            f.write("1.0\n")
            f.write("2.0\n")
            f.write("3.0\n")

        signal, fs, time = load_csv(filepath, sample_rate=1000.0, skip_rows=2)

        np.testing.assert_array_almost_equal(signal, [1.0, 2.0, 3.0])

    def test_load_csv_custom_delimiter(self):
        """Test loading CSV with custom delimiter."""
        from shock_pulse_analysis.utils.data_io import load_csv

        filepath = os.path.join(self.temp_dir, "test_tab.csv")
        with open(filepath, "w") as f:
            f.write("1.0\t10.0\n")
            f.write("2.0\t20.0\n")
            f.write("3.0\t30.0\n")

        signal, fs, time = load_csv(filepath, sample_rate=1000.0, delimiter="\t")

        # Should load first column by default
        np.testing.assert_array_almost_equal(signal, [1.0, 2.0, 3.0])


class TestLoadASCII(unittest.TestCase):
    """Tests for load_ascii function."""

    def setUp(self):
        """Create temporary directory for test files."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_single_column(self):
        """Test loading single column ASCII file."""
        from shock_pulse_analysis.utils.data_io import load_ascii

        filepath = os.path.join(self.temp_dir, "test_single.txt")
        signal_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        np.savetxt(filepath, signal_data)

        signal = load_ascii(filepath, sample_rate=1000.0)

        np.testing.assert_array_almost_equal(signal, signal_data)

    def test_load_with_skip_rows(self):
        """Test loading with header rows to skip."""
        from shock_pulse_analysis.utils.data_io import load_ascii

        filepath = os.path.join(self.temp_dir, "test_header.txt")
        with open(filepath, "w") as f:
            f.write("# Header line\n")
            f.write("1.0\n")
            f.write("2.0\n")
            f.write("3.0\n")

        signal = load_ascii(filepath, sample_rate=1000.0, skip_rows=1)

        np.testing.assert_array_almost_equal(signal, [1.0, 2.0, 3.0])

    def test_load_multi_column_select_index(self):
        """Test loading specific column from multi-column file."""
        from shock_pulse_analysis.utils.data_io import load_ascii

        filepath = os.path.join(self.temp_dir, "test_multi.txt")
        with open(filepath, "w") as f:
            f.write("1.0 10.0 100.0\n")
            f.write("2.0 20.0 200.0\n")
            f.write("3.0 30.0 300.0\n")

        signal = load_ascii(filepath, sample_rate=1000.0, column_index=1)

        np.testing.assert_array_almost_equal(signal, [10.0, 20.0, 30.0])

    def test_file_not_found(self):
        """Test that FileNotFoundError raised for missing file."""
        from shock_pulse_analysis.utils.data_io import load_ascii

        with self.assertRaises(FileNotFoundError):
            load_ascii("/nonexistent/path.txt", sample_rate=1000.0)


class TestLoadMAT(unittest.TestCase):
    """Tests for load_mat function."""

    def setUp(self):
        """Create temporary directory for test files."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_mat_with_signal_var(self):
        """Test loading MAT file with specified signal variable."""
        from scipy.io import savemat

        from shock_pulse_analysis.utils.data_io import load_mat

        filepath = os.path.join(self.temp_dir, "test_signal.mat")
        signal_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        savemat(filepath, {"acceleration": signal_data})

        signal, fs = load_mat(filepath, signal_var="acceleration", sample_rate=1000.0)

        np.testing.assert_array_almost_equal(signal.flatten(), signal_data)
        self.assertEqual(fs, 1000.0)

    def test_load_mat_with_sample_rate_var(self):
        """Test loading MAT file with sample rate variable."""
        from scipy.io import savemat

        from shock_pulse_analysis.utils.data_io import load_mat

        filepath = os.path.join(self.temp_dir, "test_with_fs.mat")
        signal_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        savemat(filepath, {"signal": signal_data, "fs": np.array([2000.0])})

        signal, fs = load_mat(filepath, signal_var="signal", sample_rate_var="fs")

        np.testing.assert_array_almost_equal(signal.flatten(), signal_data)
        self.assertEqual(fs, 2000.0)

    def test_load_mat_auto_detect_signal(self):
        """Test auto-detection of signal variable."""
        from scipy.io import savemat

        from shock_pulse_analysis.utils.data_io import load_mat

        filepath = os.path.join(self.temp_dir, "test_auto.mat")
        signal_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        savemat(filepath, {"data": signal_data})

        signal, fs = load_mat(filepath, sample_rate=1000.0)

        np.testing.assert_array_almost_equal(signal.flatten(), signal_data)

    def test_file_not_found(self):
        """Test that FileNotFoundError raised for missing file."""
        from shock_pulse_analysis.utils.data_io import load_mat

        with self.assertRaises(FileNotFoundError):
            load_mat("/nonexistent/path.mat", sample_rate=1000.0)


class TestExportResultsJSON(unittest.TestCase):
    """Tests for export_results_json function."""

    def setUp(self):
        """Create temporary directory for test files."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_export_dict_results(self):
        """Test exporting dictionary results to JSON."""
        from shock_pulse_analysis.utils.data_io import export_results_json

        filepath = os.path.join(self.temp_dir, "results.json")
        results = {
            "T_pre": 0.1,
            "T_e": 0.05,
            "T_E": 0.02,
            "T_post": 0.3,
            "noise_floor": 0.5,
        }

        export_results_json(results, filepath)

        # Read and verify
        with open(filepath, "r") as f:
            loaded = json.load(f)

        self.assertEqual(loaded["T_pre"], 0.1)
        self.assertEqual(loaded["T_e"], 0.05)
        self.assertEqual(loaded["noise_floor"], 0.5)

    def test_export_with_metadata(self):
        """Test that metadata is included when requested."""
        from shock_pulse_analysis.utils.data_io import export_results_json

        filepath = os.path.join(self.temp_dir, "results_meta.json")
        results = {"T_pre": 0.1}

        export_results_json(results, filepath, include_metadata=True)

        with open(filepath, "r") as f:
            loaded = json.load(f)

        # Should have metadata fields
        self.assertIn("metadata", loaded)
        self.assertIn("timestamp", loaded["metadata"])

    def test_export_with_numpy_arrays(self):
        """Test that numpy arrays are converted to lists."""
        from shock_pulse_analysis.utils.data_io import export_results_json

        filepath = os.path.join(self.temp_dir, "results_arrays.json")
        results = {
            "signal_peak": np.array([100.0]),
            "time_array": np.array([0.1, 0.2, 0.3]),
        }

        export_results_json(results, filepath, include_metadata=False)

        with open(filepath, "r") as f:
            loaded = json.load(f)

        self.assertEqual(loaded["signal_peak"], [100.0])
        self.assertEqual(loaded["time_array"], [0.1, 0.2, 0.3])

    def test_export_custom_indent(self):
        """Test custom indentation level."""
        from shock_pulse_analysis.utils.data_io import export_results_json

        filepath = os.path.join(self.temp_dir, "results_indent.json")
        results = {"value": 1}

        export_results_json(results, filepath, indent=4, include_metadata=False)

        with open(filepath, "r") as f:
            content = f.read()

        # With indent=4, there should be 4-space indentation
        self.assertIn("    ", content)


class TestExportResultsCSV(unittest.TestCase):
    """Tests for export_results_csv function."""

    def setUp(self):
        """Create temporary directory for test files."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_export_dict_results(self):
        """Test exporting dictionary results to CSV."""
        from shock_pulse_analysis.utils.data_io import export_results_csv

        filepath = os.path.join(self.temp_dir, "results.csv")
        results = {
            "T_pre": 0.1,
            "T_e": 0.05,
            "T_E": 0.02,
            "T_post": 0.3,
        }

        export_results_csv(results, filepath)

        # Read and verify
        with open(filepath, "r") as f:
            content = f.read()

        self.assertIn("T_pre", content)
        self.assertIn("0.1", content)

    def test_export_with_header(self):
        """Test that header row is included."""
        from shock_pulse_analysis.utils.data_io import export_results_csv

        filepath = os.path.join(self.temp_dir, "results_header.csv")
        results = {"value1": 1.0, "value2": 2.0}

        export_results_csv(results, filepath, include_header=True)

        with open(filepath, "r") as f:
            lines = f.readlines()

        # First line should be header
        self.assertIn("value1", lines[0])
        self.assertIn("value2", lines[0])

    def test_export_without_header(self):
        """Test export without header row."""
        from shock_pulse_analysis.utils.data_io import export_results_csv

        filepath = os.path.join(self.temp_dir, "results_no_header.csv")
        results = {"value1": 1.0, "value2": 2.0}

        export_results_csv(results, filepath, include_header=False)

        with open(filepath, "r") as f:
            lines = f.readlines()

        # First line should be data, not header names
        self.assertIn("1.0", lines[0])


class TestSaveProcessedSignal(unittest.TestCase):
    """Tests for save_processed_signal function."""

    def setUp(self):
        """Create temporary directory for test files."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up temporary files."""
        import shutil

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_csv_format(self):
        """Test saving signal to CSV format."""
        from shock_pulse_analysis.utils.data_io import save_processed_signal

        filepath = os.path.join(self.temp_dir, "signal.csv")
        signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        save_processed_signal(signal, sample_rate=1000.0, filepath=filepath)

        # Read back and verify
        loaded = np.loadtxt(filepath, delimiter=",", skiprows=1)
        # Should have time and signal columns
        self.assertEqual(loaded.shape[1], 2)

    def test_save_npy_format(self):
        """Test saving signal to NPY format."""
        from shock_pulse_analysis.utils.data_io import save_processed_signal

        filepath = os.path.join(self.temp_dir, "signal.npy")
        signal = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        save_processed_signal(signal, sample_rate=1000.0, filepath=filepath, format="npy")

        # Read back and verify
        loaded = np.load(filepath)
        np.testing.assert_array_almost_equal(loaded, signal)

    def test_save_txt_format(self):
        """Test saving signal to TXT format."""
        from shock_pulse_analysis.utils.data_io import save_processed_signal

        filepath = os.path.join(self.temp_dir, "signal.txt")
        signal = np.array([1.0, 2.0, 3.0])

        save_processed_signal(signal, sample_rate=1000.0, filepath=filepath, format="txt")

        # Read back
        loaded = np.loadtxt(filepath)
        np.testing.assert_array_almost_equal(loaded, signal)


if __name__ == "__main__":
    unittest.main()
