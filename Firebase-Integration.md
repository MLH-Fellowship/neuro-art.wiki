# What is Firebase?
Firebase is a platform offered by Google which provides many services which can be related to one project on their site. This grants incredible versatility while maintaining a very succinct way of keeping multiple related services seamlessly integrated into our application relatively minimal configuration.

## How do we use Firebase?
Firebase is use throughout this project in two ways:
 - Data organization
 - File storage

When we use Firebase for data organization, we're storing URLs in FireStore as strings to be recalled later. This also ensures that result and source images are related in software.

When we use Firebase for file storage, we're using Cloud Storage as provided through Google Cloud Storage's API. Firebase is, in this case, acting as middleware to provide a reference to the project in Google Cloud Console.

## Configuration
To use Firebase with this project, you'll need a Firebase project with FireStore and Cloud Firestore activated. You can find more information in Google's [documentation](https://firebase.google.com/docs?authuser=0).
Once you have your project set up, you just need to download an access key for your service account as described [here](https://firebase.google.com/docs/firestore/quickstart?authuser=0#initialize). Name your access key `cred.json`, and place it into the keyfiles folder. After that's done, just change `storage_url` on in `__init__.py` to the URL of your cloud storage bucket, and you should be all set to go!