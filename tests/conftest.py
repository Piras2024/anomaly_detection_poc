"""Path bootstrap so the suite also runs under real pytest (`python -m pytest
tests`): the pipeline modules live in seqpatchcore/ and are imported flat.
mini_pytest inserts the same paths itself (see its main())."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "seqpatchcore"))
