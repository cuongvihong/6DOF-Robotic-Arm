from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'robotarm'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),

        # ✅ thêm dòng này để cài launch files
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='cuong',
    maintainer_email='cuong@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'fw = robotarm.foward:main',
            'ik = robotarm.inverse:main',
            'trajec = robotarm.trajectory:main',
            'pid = robotarm.pid:main',
            'serial_hw = robotarm.pulse:main',

        ],
    },
)
