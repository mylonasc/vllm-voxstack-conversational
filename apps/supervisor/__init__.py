"""In-container process supervisor for vLLM.

The module is only executed inside the vLLM image; keeping it a package makes
it importable from the test suite without packaging it with the gateway.
"""
