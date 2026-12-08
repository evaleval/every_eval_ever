from typing import Literal, cast

from every_eval_ever.schema import get_schema_version

SCHEMA_VERSION: Literal['0.4.0'] = cast(Literal['0.4.0'], get_schema_version())
