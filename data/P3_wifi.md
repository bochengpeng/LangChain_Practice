# Policy ID: P3 - WiFi

Fictional campus IT helpdesk policy. No real data.

## Choosing a campus WiFi network
- Enrolled students and staff must connect laptops, phones, and tablets to the CampusNet network (WPA2/WPA3-Enterprise) using their campus account.
- External campus visitors use the CampusGuest network with a 24-hour sponsor pass issued by email or SMS; CampusGuest is bandwidth-limited and cannot reach internal lab servers.
- Visiting academics and students from partner universities should use eduroam with their home-institution credentials.

## Connecting to CampusNet on Windows
- Select the CampusNet network, enter your full campus email address and campus account password, and click Connect.
- When prompted, verify and accept the ca.campusnet.local root security certificate.

## Connecting to CampusNet on macOS and iOS
- On macOS and iOS devices, first connect to the setup portal at wifi-setup.campus.local to download and install the CampusNet Onboarding Profile.
- After installing the profile in System Settings or Settings, sign in to CampusNet with your campus account.
- Manual connection on macOS or iOS without the CampusNet Onboarding Profile fails certificate validation.

## Connecting to CampusNet on Android
- Select CampusNet and set EAP method to PEAP, Phase 2 authentication to MSCHAPv2, CA certificate to Use system certificates, and Domain to campusnet.local.
- Enter your full campus email as Identity and your campus account password to connect.

## Connecting to CampusNet on Linux and Chromebook
- Download the campusnet-ca.pem certificate bundle from the IT portal before connecting.
- Configure WPA2-Enterprise with PEAP and MSCHAPv2, pointing the CA certificate to campusnet-ca.pem.
- On Chromebooks, import campusnet-ca.pem first under chrome://certificate-manager before selecting CampusNet.

## Troubleshooting WiFi login failures
- If CampusNet login fails, forget the CampusNet network and reconnect using your current campus account password.
- On macOS and iOS, also remove any expired CampusNet Onboarding Profile and reinstall a fresh profile before reconnecting.
- If reconnecting still fails, contact the IT Helpdesk Desk in person or via the helpdesk portal.

## Dormitory WiFi and smart devices
- In student dormitories, laptops and phones still connect to CampusNet or the room wall Ethernet port.
- Smart TVs, media sticks, and game consoles do not support WPA2-Enterprise and must register their MAC address on the Dorm Device Portal to connect to CampusDorm-WiFi.
