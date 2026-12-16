"""Types for the part of boto3 that vecbench uses. boto3 ships no type information.

Service clients are generated at runtime from AWS models, so a client is ``Any`` here; the
code that uses one checks the values it reads.
"""

from typing import Any

from boto3 import session as session

def client(service_name: str, region_name: str | None = ..., **kwargs: Any) -> Any: ...
