from setuptools import setup

package_name = 'amr_demo'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/mission.launch.py']),
        ('share/' + package_name + '/config', ['config/mission.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Book author',
    maintainer_email='author@example.com',
    description='Battery, charger and docking nodes for the running example.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'battery_node = amr_demo.battery_node:main',
            'charger_node = amr_demo.charger_node:main',
            'dock_server = amr_demo.dock_server:main',
            'battery_monitor = amr_demo.battery_monitor:main',
        ],
    },
)
