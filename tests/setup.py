"""
ASIE (Aadhaar System Intelligence Engine) Setup
"""

from setuptools import setup, find_packages

setup(
    name="asie",
    version="0.1.0",
    description="Aadhaar System Intelligence Engine - Anomaly detection and intelligence generation for Aadhaar enrollment data",
    author="ASIE Team",
    packages=find_packages(exclude=['tests*', 'datasets*', 'outputs*', 'specs*']),
    python_requires='>=3.10',
    install_requires=[
        'pandas>=2.0.0',
        'numpy>=1.24.0',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'reportlab>=4.0.0',
        'streamlit>=1.28.0',
        'python-dotenv>=1.0.0',
        'requests>=2.31.0',
        'scipy>=1.11.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.4.0',
            'pytest-cov>=4.1.0',
        ]
    },
    entry_points={
        'console_scripts': [
            'asie=asie.cli:main',
        ],
    },
    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
    ],
)
