import speech_recognition as sr

print("Search for microphones...")
mics = sr.Microphone.list_microphone_names()

if not mics:
    print("Error: No microphones found!")
else:
    print("\nAvailable microphones:")
    for index, name in enumerate(mics):
        print(f"Index {index}: {name}")

print("\n(Note the 'Index' number of the one you want to use)")