from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt") as f:
    requirements = [l.strip() for l in f if l.strip() and not l.startswith("#")]

setup(
    name="pild-evaluation",
    version="1.0.0",
    author="Ahmed Soltani, Ryan Chanchah, Skander Darghouth, Khalil Ben Rejeb",
    author_email="ahmed.soltani@medtech.tn",
    description="Graded Prompt Engineering for Physical Reasoning in LLMs",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/nouniiefhizuf/pild-evaluation",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=requirements,
    extras_require={
        "dev": ["pytest>=7.0", "black>=23.0", "ruff>=0.1.0", "jupyter>=1.0"],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
