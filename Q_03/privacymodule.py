class VoicePrivacyModule:
    def __init__(self):
        self.sr= 22050
        
    def pitch_shift_librosa(self, audio, sr, n_steps):
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
    
    def time_stretch(self, audio, rate):
        return librosa.effects.time_stretch(audio, rate=rate)

    def extract_pitch(self, audio, sr):
        # calculates avg pitch of audio
        pitches, magnitudes= librosa.piptrack(y=audio, sr=sr)
        pitch_values= pitches[pitches > 0]
        return np.mean(pitch_values) if len(pitch_values) > 0 else 0
    
    def obfuscate_voice(self, audio, sr, target_gender='female', target_age='young'):
        audio = audio.astype(np.float32)
        # Extracting pitch to determine original characteristics by librosa's pitch detection
        original_pitch= self.extract_pitch(audio, sr)
        avg_pitch= original_pitch if original_pitch> 0 else 150
        print(f"Original average pitch: {avg_pitch:.0f} Hz")
        # Determining pitch shift based on target
        if target_gender == 'female':
            # Raising pitch for male to female transformation
            if avg_pitch< 180:
                pitch_steps= 8  # Increase pitch by 8 semitones
                print("....Transforming male voice to female")
            else:
                pitch_steps= 4
                print("....Making voice more feminine")
        elif target_gender== 'male':
            # Lower pitch for female to male transformation
            if avg_pitch> 180:
                pitch_steps= -8  # Decreasing pitch by 8 semitones
                print("....Transforming female voice to male")
            else:
                pitch_steps= -4
                print("....Making voice more masculine")
        else:
            pitch_steps= 0
            print("....Keeping pitch neutral")
        # Applying pitch shift
        audio_transformed= self.pitch_shift_librosa(audio,sr,pitch_steps)
        transformed_pitch= self.extract_pitch(audio_transformed,sr)
        pitch_change= transformed_pitch -original_pitch
        pitch_change_percent= (pitch_change/original_pitch*100) if original_pitch > 0 else 0
        print(f"Transformed pitch: {transformed_pitch:.0f} Hz")
        print(f"Pitch change: {pitch_change:+.0f} Hz ({pitch_change_percent:+.1f}%)")

        time_rate=1.0
        # Applying time stretch for age
        if target_age== 'young':
            time_rate= 0.95
            print("....Making voice sound younger (faster)")
            audio_transformed= self.time_stretch(audio_transformed, time_rate)
        elif target_age== 'old':
            time_rate= 1.05  # Slightly slower
            print("....Making voice sound older (slower)")
            audio_transformed = self.time_stretch(audio_transformed, time_rate)
        # Normalizing volume
        audio_transformed= audio_transformed /np.max(np.abs(audio_transformed))
        # Verifying content preservation with ASR
        print("\n")
        print("Verifying content preservation...")
        original_text= transcribe_audio(audio, sr)
        transformed_text= transcribe_audio(audio_transformed, sr)
        print(f"Original text: '{original_text}'")
        print(f"Transformed text: '{transformed_text}'")
        text_match = original_text == transformed_text    
        if text_match:
            print("content perfectly preserved!")
        else:
            print("content changed slightly")
        actual_pitch_shift= transformed_pitch- original_pitch
        expected_pitch_shift= pitch_steps* 12.5
        return audio_transformed, {
            'original_text': original_text,
            'transformed_text': transformed_text,
            'content_preserved': text_match,
            'original_pitch': float(original_pitch),
            'transformed_pitch': float(transformed_pitch),
            'pitch_change_hz': float(pitch_change),
            'pitch_change_percent': float(pitch_change_percent),
            'pitch_steps_applied': pitch_steps,
            'time_stretch_applied': time_rate,
            'target_gender': target_gender,
            'target_age': target_age
        }
