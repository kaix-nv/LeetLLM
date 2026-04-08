from setuptools import setup, find_packages

setup(
    name="leetllm",
    version="0.1.0",
    description="Educational implementations of LLM components",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
    ],
    extras_require={
        "test": ["pytest>=7.0.0"],
    },
)
