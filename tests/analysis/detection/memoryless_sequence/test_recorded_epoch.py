"""Which recorded epochs the memoryless runner runs (``recorded_epoch.find_epochs``).

The register's selected epochs' canonical HPC decodes are listed, and every
other decode under the root is left out with its reason.
"""

from continuum_swr_replay.analysis.detection.detection_inputs import input_paths
from continuum_swr_replay.analysis.detection.memoryless_sequence.recorded_epoch import (
    NOT_PENDING,
    find_epochs,
)
from tests.support._analyzed_epochs import analyzed_keys


def touch(path):
    path.write_bytes(b"")


class TestFindEpochs:
    def write_decode(self, root, epoch_id, *, data_over_time=True):
        paths = input_paths(epoch_id, root)
        touch(paths["detector"])
        if data_over_time:
            touch(paths["data_over_time"])

    def test_the_analyzed_epochs_canonical_decodes(self, tmp_path):
        for epoch_id in ("a20200101_02_r1_HPC", "a20200101_04_r2_HPC"):
            self.write_decode(tmp_path, epoch_id)

        epochs, skipped = find_epochs(
            None,
            tmp_path,
            analyzed_keys("a20200101_02_r1_HPC", "a20200101_04_r2_HPC"),
        )

        assert epochs == ["a20200101_02_r1_HPC", "a20200101_04_r2_HPC"]
        assert skipped == {}

    def test_an_analyzed_epoch_is_kept_without_its_decode(self, tmp_path):
        """Kept, so that ``run_one`` records it as failed, never left out."""
        self.write_decode(tmp_path, "a20200101_04_r2_HPC", data_over_time=False)

        epochs, skipped = find_epochs(
            None,
            tmp_path,
            analyzed_keys(
                "a20200101_02_r1_HPC", "a20200101_04_r2_HPC", "a20200101_06_r3_HPC"
            ),
        )

        assert epochs == [
            "a20200101_02_r1_HPC",
            "a20200101_04_r2_HPC",
            "a20200101_06_r3_HPC",
        ]
        assert skipped == {}

    def test_what_is_left_out_is_recorded_with_its_reason(self, tmp_path):
        self.write_decode(tmp_path, "a20200101_02_r1_HPC")
        self.write_decode(tmp_path, "a20200101_04_r2_HPC")
        self.write_decode(tmp_path, "a20200101_02_r1_HPC_all")
        self.write_decode(tmp_path, "a20200101_08_r4_HPC_bogus")

        epochs, skipped = find_epochs(
            None, tmp_path, analyzed_keys("a20200101_02_r1_HPC")
        )

        assert epochs == ["a20200101_02_r1_HPC"]
        assert skipped["a20200101_04_r2_HPC"] == (
            "not an analyzed epoch in the epoch register"
        )
        assert "variant" in skipped["a20200101_02_r1_HPC_all"]
        assert "no decode appends" in skipped["a20200101_08_r4_HPC_bogus"]

    def test_variants_of_analyzed_epochs_can_be_asked_for(self, tmp_path):
        self.write_decode(tmp_path, "a20200101_02_r1_HPC")
        self.write_decode(tmp_path, "a20200101_02_r1_HPC_all")
        self.write_decode(tmp_path, "a20200101_04_r2_HPC_all")
        self.write_decode(
            tmp_path, "a20200101_02_r1_HPC_non_stationary", data_over_time=False
        )

        epochs, skipped = find_epochs(
            None,
            tmp_path,
            analyzed_keys("a20200101_02_r1_HPC"),
            include_variants=True,
        )

        assert epochs == ["a20200101_02_r1_HPC", "a20200101_02_r1_HPC_all"]
        assert skipped == {
            "a20200101_04_r2_HPC_all": "not an analyzed epoch in the epoch register",
            "a20200101_02_r1_HPC_non_stationary": "missing data_over_time",
        }

    def test_a_pending_run_says_why_it_left_an_analyzed_decode_out(self, tmp_path):
        self.write_decode(tmp_path, "a20200101_02_r1_HPC")  # analyzed
        self.write_decode(tmp_path, "a20200101_04_r2_HPC")  # pending

        epochs, skipped = find_epochs(
            None,
            tmp_path,
            analyzed_keys("a20200101_04_r2_HPC"),
            left_out=NOT_PENDING,
        )

        assert epochs == ["a20200101_04_r2_HPC"]
        assert skipped == {
            "a20200101_02_r1_HPC": "not a pending epoch in the epoch register"
        }

    def test_an_animal_restricts_the_search(self, tmp_path):
        for epoch_id in ("a20200101_02_r1_HPC", "b20200101_02_r1_HPC"):
            self.write_decode(tmp_path, epoch_id)

        epochs, skipped = find_epochs(
            "b",
            tmp_path,
            analyzed_keys("a20200101_02_r1_HPC", "b20200101_02_r1_HPC"),
        )

        assert epochs == ["b20200101_02_r1_HPC"]
        assert skipped == {}
