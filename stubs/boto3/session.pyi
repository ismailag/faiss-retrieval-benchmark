from typing import Any

class Session:
    def __init__(self, **kwargs: Any) -> None: ...
    def client(
        self,
        service_name: str,
        region_name: str | None = ...,
        aws_access_key_id: str | None = ...,
        aws_secret_access_key: str | None = ...,
        **kwargs: Any,
    ) -> Any: ...
