class HTTPError(Exception):
    """An error whose message is safe to show to the user."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
