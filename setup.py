from setuptools import find_packages, setup
from typing import List

HYPHEN_E_DOT = '-e .'

def get_requirements(file_path: str) -> List[str]:
    '''
    Returns the list of requirements from requirements.txt
    '''
    with open(file_path) as file_obj:
        requirements = [req.strip() for req in file_obj.readlines()]
    if HYPHEN_E_DOT in requirements:
        requirements.remove(HYPHEN_E_DOT)
    return requirements

setup(
    name='mlproject_regression',
    version='0.0.1',
    author='Prasanth-28-01',
    author_email='prasanthh2000@gmail.com',
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt')
)