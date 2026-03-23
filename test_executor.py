"""
End-to-end test: execute the generated GemPy code
"""
import sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.environ['DASHSCOPE_API_KEY'] = 'your api key'

# Read the generated code
code_file = Path(__file__).parent / 'test_output' / 'generated_model.py'
if not code_file.exists():
    print('ERROR: generated_model.py not found. Run LLM code generation first.')
    sys.exit(1)

code = code_file.read_text(encoding='utf-8')

# Replace CSV paths to point to test_data
code = code.replace(
    'contact_path = "contacts.csv"',
    'contact_path = r"test_data/contacts_test.csv"'
).replace(
    'orientation_path = "orientations.csv"',
    'orientation_path = r"test_data/orientations_test.csv"'
)

print('Executing generated code...')
print('='*60)

# Execute in sandbox
import io, traceback
old_stdout = sys.stdout
old_stderr = sys.stderr
sys.stdout = io.StringIO()
sys.stderr = io.StringIO()

sandbox_globals = {
    '__name__': '__nl2gempy_test__',
    '__file__': str(code_file),
}

try:
    exec(code, sandbox_globals)
    result = sandbox_globals.get('result')
    stdout = sys.stdout.getvalue()
    stderr = sys.stderr.getvalue()

    sys.stdout = old_stdout
    sys.stderr = old_stderr

    if result:
        print('SUCCESS! Model computed.')
        print('Model:', type(result.get('model')))
        print('Plot path:', result.get('plot_path'))
        if os.path.exists(result.get('plot_path', '')):
            print('Screenshot saved:', os.path.getsize(result.get('plot_path')), 'bytes')
        else:
            print('Screenshot NOT found at:', result.get('plot_path'))
    else:
        print('Code ran but no result returned')

    if stderr:
        print('\nStderr:', stderr[:500])

except Exception as e:
    sys.stdout = old_stdout
    sys.stderr = old_stderr
    print('ERROR:', e)
    traceback.print_exc()
