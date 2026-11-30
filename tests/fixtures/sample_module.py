"""Sample module used by the chunker tests."""
import os

CONSTANT = 42


# Adds two numbers.
def add(a, b):
    """Return a + b."""
    return a + b


@decorator
class Greeter(Base):
    """Greets people.

    Longer description.
    """

    greeting: str = "hello"

    def greet(self, name):
        def inner():
            return name
        return f"{self.greeting}, {inner()}"

    async def agreet(self, name):
        return self.greet(name)


if os.environ.get("X"):
    def maybe():
        return 1
