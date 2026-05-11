"""
AI vs Human Text Detector - Main Application
Provides both GUI and command-line interfaces
"""


import argparse
from detector import TextDetector



def run_cli():
    """Run command-line interface"""
   
    
    detector = TextDetector()
    
    print("\nLoading AI model...")
    if not detector.load_model():
        print("\n Failed to load model. Please run 'python train.py' first.")
        return
    
    print("\n" + "="*50)
    print(" TYPE 'exit' TO QUIT")
    print(" TYPE 'info' FOR MODEL INFO")
    print("="*50)
    
    while True:
        print("\n  Enter text to analyze: ", end='')
        user_input = input()
        
        if user_input.lower() == 'exit':
            print("\n Goodbye!")
            break
        
        if user_input.lower() == 'info':
            info = detector.get_model_info()
            print("\n Model Information:")
            for key, value in info.items():
                print(f"   {key}: {value}")
            continue
        
        if len(user_input.strip()) < 10:
            print("  Text too short. Please provide at least 10 characters.")
            continue
        
        # Get prediction
        prediction, confidence = detector.predict(user_input)
        
        if prediction is None:
            print(" Error analyzing text. Please try again.")
            continue
        
        # Display result
        print("\n" + "-"*40)
        if prediction == 0:
            print("RESULT: HUMAN-WRITTEN")
            print(f"Confidence: {confidence:.1f}%")
        else:
            print("RESULT: AI-GENERATED")
            print(f"Confidence: {confidence:.1f}%")
        
        # Show confidence level indicator
        if confidence >= 90:
            print("High confidence prediction")
        elif confidence >= 70:
            print("Medium confidence prediction")
        elif confidence >= 50:
            print("Low confidence - consider providing more text")
        else:
            print("Very low confidence - text may be ambiguous")
        
        print("-"*40)

def run_gui():
    """Launch GUI application"""
    try:
        import tkinter as tk
        from tkinter import ttk, scrolledtext, messagebox
        import threading
        
        class TextDetectorGUI:
            """Main GUI class"""
            
            def __init__(self, root):
                self.root = root
                self.root.title("AI vs Human Text Detector")
                self.root.geometry("850x750")
                self.root.configure(bg='#f0f0f0')
                
                # Initialize detector
                self.detector = TextDetector()
                
                # Setup UI first
                self.setup_ui()
                
                # Then load model
                self.load_model()
            
            def setup_ui(self):
                """Setup the user interface"""
                
                # Title
                title_frame = tk.Frame(self.root, bg='#2c3e50', height=80)
                title_frame.pack(fill='x')
                
                title_label = tk.Label(title_frame, text="AI vs Human Text Detector", 
                                      font=('Arial', 20, 'bold'), 
                                      fg='white', bg='#2c3e50')
                title_label.pack(pady=20)
                
                # Main content
                main_frame = tk.Frame(self.root, bg='#f0f0f0', padx=20, pady=20)
                main_frame.pack(fill='both', expand=True)
                
                # Input section
                input_label = tk.Label(main_frame, text="📝 Enter Text to Analyze:", 
                                      font=('Arial', 12, 'bold'), 
                                      bg='#f0f0f0')
                input_label.pack(anchor='w', pady=(0, 5))
                
                # Text input area
                self.text_input = scrolledtext.ScrolledText(
                    main_frame, height=12, font=('Arial', 11), 
                    wrap=tk.WORD, relief='solid', borderwidth=1
                )
                self.text_input.pack(fill='both', expand=True, pady=(0, 15))
                
                # Buttons frame
                button_frame = tk.Frame(main_frame, bg='#f0f0f0')
                button_frame.pack(fill='x', pady=(0, 15))
                
                # Example button
                example_btn = tk.Button(button_frame, text="📋 Load Example", 
                                       command=self.load_example,
                                       bg='#3498db', fg='white', 
                                       font=('Arial', 10), cursor='hand2')
                example_btn.pack(side='left', padx=(0, 10))
                
                # Clear button
                clear_btn = tk.Button(button_frame, text="Clear", 
                                     command=self.clear_text,
                                     bg='#95a5a6', fg='white', 
                                     font=('Arial', 10), cursor='hand2')
                clear_btn.pack(side='left')
                
                # Analyze button
                self.analyze_btn = tk.Button(main_frame, text="🔍 Analyze Text", 
                                            command=self.analyze_text,
                                            bg='#27ae60', fg='white', 
                                            font=('Arial', 14, 'bold'), 
                                            height=2, cursor='hand2')
                self.analyze_btn.pack(fill='x', pady=(0, 15))
                
                # Result section
                result_frame = tk.Frame(main_frame, bg='white', relief='solid', borderwidth=1)
                result_frame.pack(fill='x', pady=(0, 15))
                
                result_label = tk.Label(result_frame, text="Analysis Result:", 
                                       font=('Arial', 12, 'bold'), 
                                       bg='white')
                result_label.pack(anchor='w', padx=10, pady=(10, 0))
                
                self.result_text = tk.Label(result_frame, text="Waiting for input...", 
                                           font=('Arial', 14), 
                                           bg='white', fg='#7f8c8d')
                self.result_text.pack(pady=20, padx=10)
                
                self.confidence_text = tk.Label(result_frame, text="", 
                                               font=('Arial', 10), 
                                               bg='white', fg='#7f8c8d')
                self.confidence_text.pack(pady=(0, 10))
                
                # Status bar
                status_frame = tk.Frame(self.root, bg='#34495e', height=40)
                status_frame.pack(fill='x', side='bottom')
                
                self.status_label = tk.Label(status_frame, text="Initializing...", 
                                            font=('Arial', 9), 
                                            fg='white', bg='#34495e')
                self.status_label.pack(side='left', padx=10, pady=10)
                
                # Tips section
                info_frame = tk.Frame(main_frame, bg='#ecf0f1', relief='solid', borderwidth=1)
                info_frame.pack(fill='x')
                
                tips_text = """
                Tips for Best Results:
                • Provide at least 50-100 characters for accurate detection
                • Works best with English text
                • Longer texts (100+ words) give more reliable results
                • Creative or poetic texts may have lower confidence
                """
                
                info_label = tk.Label(info_frame, text=tips_text, 
                                     font=('Arial', 9), 
                                     bg='#ecf0f1', justify='left')
                info_label.pack(anchor='w', padx=10, pady=10)
                
                # Disable analyze button until model loads
                self.analyze_btn.config(state='disabled')
            
            def load_model(self):
                """Load the pre-trained model"""
                self.update_status("Loading AI model...")
                
                def load():
                    success = self.detector.load_model()
                    if success:
                        self.root.after(0, lambda: self.update_status("Model ready! Enter text to analyze."))
                        self.root.after(0, lambda: self.analyze_btn.config(state='normal'))
                    else:
                        self.root.after(0, lambda: self.update_status("Model not found. Run 'python train.py' first."))
                        self.root.after(0, lambda: self.analyze_btn.config(state='disabled'))
                        self.root.after(0, lambda: messagebox.showerror(
                            "Model Not Found", 
                            "No trained model found!\n\nPlease run 'python train.py' first to train the model."
                        ))
                
                threading.Thread(target=load, daemon=True).start()
            
            def load_example(self):
                """Load example text"""
                example = """I remember when I first started learning to code. It was frustrating at first - nothing worked the way I expected. But after hours of debugging and countless Google searches, something clicked. That feeling when you finally solve a problem you've been stuck on for days is absolutely incredible. Programming taught me patience and persistence more than anything else."""
                
                self.text_input.delete(1.0, tk.END)
                self.text_input.insert(1.0, example)
                self.update_status("Example text loaded. Click 'Analyze' to test.")
            
            def clear_text(self):
                """Clear input text"""
                self.text_input.delete(1.0, tk.END)
                self.result_text.config(text="Waiting for input...", fg='#7f8c8d')
                self.confidence_text.config(text="")
                self.update_status("Text cleared. Enter new text to analyze.")
            
            def analyze_text(self):
                """Analyze the input text"""
                
                text = self.text_input.get(1.0, tk.END).strip()
                
                if not text or len(text) < 10:
                    self.result_text.config(text="Text too short!", fg='#e74c3c')
                    self.confidence_text.config(text="Please provide at least 10 characters for analysis.")
                    self.update_status("Analysis failed: Text too short")
                    return
                
                # Disable button during analysis
                self.analyze_btn.config(state='disabled', text="Analyzing...")
                
                def analyze():
                    prediction, confidence = self.detector.predict(text)
                    
                    def update_ui():
                        if prediction is None:
                            self.result_text.config(text="Error analyzing text", fg='#e74c3c')
                            self.confidence_text.config(text="Model error. Please try again.")
                            self.update_status("Analysis failed: Model error")
                        else:
                            # Update result
                            if prediction == 1:
                                self.result_text.config(text="AI-GENERATED", fg='#e67e22')
                            else:
                                self.result_text.config(text="HUMAN-WRITTEN", fg='#2980b9')
                            
                            # Update confidence with color indicator
                            confidence_text = f"Confidence: {confidence:.1f}%"
                            if confidence < 60:
                                confidence_text += " Low confidence - provide more text"
                            elif confidence > 90:
                                confidence_text += " High confidence"
                            else:
                                confidence_text += "Medium confidence"
                            
                            self.confidence_text.config(text=confidence_text)
                            self.update_status(f"Analysis complete - {self.result_text.cget('text')} ({confidence:.0f}% confidence)")
                        
                        self.analyze_btn.config(state='normal', text="Analyze Text")
                    
                    self.root.after(0, update_ui)
                
                # Show analyzing status
                self.result_text.config(text="Analyzing...", fg='#7f8c8d')
                self.confidence_text.config(text="Processing text with AI model...")
                self.update_status("Analyzing text, please wait...")
                
                # Run analysis in thread to keep UI responsive
                thread = threading.Thread(target=analyze, daemon=True)
                thread.start()
            
            def update_status(self, message):
                """Update status bar"""
                if hasattr(self, 'status_label'):
                    self.status_label.config(text=message)
        
        # Launch GUI
        root = tk.Tk()
        app = TextDetectorGUI(root)
        root.mainloop()
        
    except ImportError as e:
        print(f"❌ GUI error: {e}")
        print("\nFalling back to CLI mode...")
        run_cli()
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        print("\nFalling back to CLI mode...")
        run_cli()

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='AI vs Human Text Detector',
        epilog='Examples:\n'
               '  python main.py --mode gui\n'
               '  python main.py --mode cli\n'
               '  python main.py --text "Your text here"'
    )
    parser.add_argument('--mode', choices=['cli', 'gui'], default='gui',
                       help='Run in CLI mode or GUI mode (default: gui)')
    parser.add_argument('--text', type=str,
                       help='Analyze single text (CLI mode only)')
    
    args = parser.parse_args()
    
    if args.mode == 'gui':
        run_gui()
    else:
        if args.text:
            # Single text analysis
            detector = TextDetector()
            if detector.load_model():
                prediction, confidence = detector.predict(args.text)
                if prediction is None:
                    print("Error analyzing text")
                elif prediction == 0:
                    print(f"HUMAN-WRITTEN (Confidence: {confidence:.1f}%)")
                else:
                    print(f"AI-GENERATED (Confidence: {confidence:.1f}%)")
            else:
                print("Failed to load model. Run 'python train.py' first.")
        else:
            run_cli()

if __name__ == "__main__":
    main()