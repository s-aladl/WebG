// Run the training package (training/alphazero) with the project's .venv Python, on any
// platform: npm run ai:loop -- --run ../training-runs/az-v1 --iterations 1
import { existsSync } from 'node:fs'
import { spawn } from 'node:child_process'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../', import.meta.url))
const python = join(root, '.venv', process.platform === 'win32' ? 'Scripts' : 'bin', process.platform === 'win32' ? 'python.exe' : 'python')
const commands = {
  loop: ['-u', '-m', 'alphazero.loop'],
  bench: ['-m', 'alphazero.bench_inference'],
  fixtures: ['-m', 'alphazero.fixtures'],
  test: ['-m', 'unittest', 'discover', '-s', 'tests', '-v'],
}
const mode = process.argv[2]
if (!commands[mode]) {
  console.error(`Use one of: ${Object.keys(commands).join(', ')}.`)
  process.exitCode = 1
} else if (!existsSync(python)) {
  console.error('Create .venv and install training/requirements-cpu.lock.txt first (docs/ai.md, "Setup").')
  process.exitCode = 1
} else {
  const child = spawn(python, [...commands[mode], ...process.argv.slice(3)], { cwd: join(root, 'training'), stdio: 'inherit', windowsHide: true })
  child.on('error', error => { console.error(`Could not start Python: ${error.message}`); process.exitCode = 1 })
  child.on('exit', (code, signal) => { process.exitCode = code ?? (signal === 'SIGINT' ? 130 : 1) })
}
