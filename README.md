# exec-sandbox

[![CI](https://github.com/dualeai/exec-sandbox/actions/workflows/test.yml/badge.svg)](https://github.com/dualeai/exec-sandbox/actions/workflows/test.yml)
[![CodSpeed Badge](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://codspeed.io/dualeai/exec-sandbox?utm_source=badge)
[![Coverage](https://img.shields.io/codecov/c/github/dualeai/exec-sandbox)](https://codecov.io/gh/dualeai/exec-sandbox)
[![PyPI](https://img.shields.io/pypi/v/exec-sandbox)](https://pypi.org/project/exec-sandbox/)
[![Python](https://img.shields.io/pypi/pyversions/exec-sandbox)](https://pypi.org/project/exec-sandbox/)
[![License](https://img.shields.io/pypi/l/exec-sandbox)](https://opensource.org/licenses/Apache-2.0)

exec-sandbox runs untrusted code, such as code that [an AI agent writes](#use-with-an-ai-agent), in QEMU microVMs on your own Linux or macOS hosts. Each session gets its own VM and Linux kernel, isolated by hardware virtualization (KVM or HVF). A container shares the host kernel. You need no cloud account and no API key. Use it from Python (an asyncio library) or from the command line (`sbx`), to run Python, JavaScript, TypeScript or shell code.

```python
import asyncio

from exec_sandbox import Language, Scheduler, VmSpec


async def main() -> None:
    async with Scheduler() as scheduler:
        # Language.PYTHON, Language.JAVASCRIPT or Language.RAW
        async with await scheduler.new(VmSpec(language=Language.PYTHON)) as session:
            await session.exec("x = 41")  # The session keeps its state between calls
            result = await session.exec("print(x + 1)")
            print(result.stdout)  # 42
            print(result.exit_code)  # 0


asyncio.run(main())
```

## Contents

- **Overview:** [Features](#features) · [Security](#security)
- **Start:** [Install](#install) · [Quick start](#quick-start)
- **Use:** [Sessions](#sessions) · [Files](#files) · [Packages](#packages) · [Network](#network) · [Guest environment](#guest-environment) · [Saved instances](#saved-instances)
- **Operate:** [Linux host setup](#linux-host-setup) · [VM images and offline use](#vm-images-and-offline-use) · [Performance](#performance) · [Caches and disk use](#caches-and-disk-use) · [Instance store operations](#instance-store-operations)
- **Reference:** [Configuration](#configuration) · [API reference](#api-reference) · [CLI reference](#cli-reference) · [Errors and recovery](#errors-and-recovery) · [Limits](#limits) · [Key terms](#key-terms)
- **Project:** [Contributing](#contributing) · [License](#license)

## Features

- **Isolated by default.** Up to 8 layers isolate the code from your host and from other sessions, and the network is off. Turn it on for all destinations or for an allow-list of domains, and forward VM ports to the host ([Security](#security), [Network](#network)).
- **Fast start, many VMs per host.** With KVM or HVF, a VM starts in under 1 ms from the warm pool, or in about 50-60 ms from a memory snapshot of a `VmSpec` that ran before ([Performance](#performance)). CPU and memory overcommit fit many VMs on each host ([Many VMs per host](#many-vms-per-host)).
- **Sessions keep state.** Variables, imports, files and processes stay between `exec()` calls. Stream the output while the code runs, and move files of up to 500 MiB ([Sessions](#sessions), [Files](#files)).
- **Languages and packages.** Python 3.14, JavaScript and TypeScript on Bun 1.4, and Bash. PyPI or npm packages install once per `VmSpec`; later VMs start with them ([Packages](#packages)).
- **Save and continue.** `save()` stores the RAM, processes and files of a session, encrypted, in S3 or a local folder. `reuse()` continues it later, also on another host of the same kind; many sessions can start from one save ([Saved instances](#saved-instances)).
- **Errors that say what to do.** Every run-time error has an `action`, such as `RETRY` or `ROUTE`, and a `code`: your application picks the next step from them ([Errors and recovery](#errors-and-recovery)).
- **Runs on your hosts.** Linux or macOS, x64 or arm64, with KVM, HVF or software emulation: a server, a Mac, a cloud VM or a container ([Install](#install)). `sbx prefetch` prepares offline hosts ([Offline hosts and Docker](#offline-hosts-and-docker)).

## Security

- Each session runs in its own QEMU microVM, with its own Linux kernel. Sessions never share a VM, and `close()` destroys it.
- In the VM, the guest agent runs your code as a non-root user and streams stdout and stderr back.
- The root filesystem is read-only. `/home/user` is a writable ext4 disk.

### Isolation layers

| Layer | Technology | Protection |
|-------|------------|------------|
| 1 | Hardware virtualization | The CPU hardware isolates each VM, with KVM or HVF |
| 2 | Hardened guest kernel | No modules, no io_uring, no eBPF, slab and memory hardening, about 480 kernel options turned off |
| 3 | Unprivileged QEMU | QEMU runs as your user, or as `qemu-vm` on Linux ([Linux host setup](#linux-host-setup)); all VMs of a host share this user |
| 4 | Non-root REPL (UID 1000) | Blocks mount, ptrace, raw sockets, kernel modules |
| 5 | seccomp | A filter on the QEMU process; Linux, when QEMU supports `-sandbox` |
| 6 | cgroups v2 | Memory, CPU and process limits per VM; Linux, with a delegated cgroup ([Linux host setup](#linux-host-setup)) |
| 7 | Namespaces | PID, network, mount, UTS and IPC namespaces for QEMU; Linux, when exec-sandbox runs as root or with `CAP_SYS_ADMIN` ([Linux host setup](#linux-host-setup)) |
| 8 | Socket authentication (SO_PEERCRED/LOCAL_PEERCRED) | Checks the identity of the QEMU process |

### Guarantees

- **Network off by default.** Set `allow_network=True` to turn it on.
- **Domain allow-list.** DNS resolves only the allowed domains. The guest reaches them with TLS on port 443, to an allowed server name (SNI) that resolves to the destination IP.
- **Package allow-list.** By default, `new()` accepts the top 10,000 PyPI and npm packages.
- **Different random output in each VM**, also in VMs that start from one memory snapshot or one saved instance ([Random values in VMs from one save](#random-values-in-vms-from-one-save)).

### Supply chain

exec-sandbox checks each download against its SHA-256 digest ([How images download](#how-images-download)). Release assets have [provenance attestations](https://docs.github.com/en/actions/security-guides/using-artifact-attestations-to-establish-provenance-for-builds): check a file with `gh attestation verify <file> --repo dualeai/exec-sandbox`. Each [release](https://github.com/dualeai/exec-sandbox/releases) includes an SBOM (CycloneDX and SPDX) of the Python dependencies.

### Report a vulnerability

Follow the [security policy](https://github.com/dualeai/exec-sandbox/blob/main/SECURITY.md).

## Install

- **Python:** 3.12, 3.13, 3.14 (including free-threaded).
- **OS:** Linux or macOS, x64 or arm64. On Windows, use WSL2. On native Windows, `import exec_sandbox` raises an error with `code == "PLATFORM_UNSUPPORTED"`: to fall back to another backend, catch `Exception` at the import.
- **QEMU:** 8.0 or later; 11.0 or later for memory snapshots ([Snapshot cache](#snapshot-cache)) and [saved instances](#saved-instances). ARM64 without KVM or HVF needs 9.0.4 or later.
- **Hardware acceleration:** KVM (Linux) or HVF (macOS), recommended (~5-8x faster). Without it, QEMU uses software emulation (TCG). For production, use Linux hosts with KVM: bare-metal machines, or VMs with nested virtualization.
- **x86 CPU with KVM or HVF:** x86-64-v3 (Intel Haswell, AMD Zen 1 or newer); else the `Scheduler` start raises `ConfigError` (`HOST_DEPENDENCY`).

### Install the package

```bash
uv add exec-sandbox              # Core library
uv add "exec-sandbox[cli]"       # + the sbx command line and local saved instances
uv add "exec-sandbox[s3]"        # + saved instances and the snapshot cache in S3 (and local saved instances)
```

With pip, use `pip install` with the same names. For `sbx` with the `s3` store, install `exec-sandbox[cli,s3]`.

### Install QEMU

```bash
brew install qemu                             # macOS
apt install qemu-system qemu-utils            # Ubuntu/Debian
sudo usermod -aG kvm $USER                    # Linux: KVM access for your user (then log in again)
test -r /dev/kvm -a -w /dev/kvm && echo ok    # Linux: ok means your user can use KVM
sysctl kern.hv_support                        # macOS: kern.hv_support: 1 means HVF is available
```

- **Binaries.** exec-sandbox uses `qemu-system-x86_64` or `qemu-system-aarch64` from `/usr/bin/`, else from `PATH`, and `qemu-img` and `qemu-storage-daemon` from `PATH`.
- **Version.** Check it with `/usr/bin/qemu-system-x86_64 --version` (or `qemu-system-aarch64`). Ubuntu 24.04 ships 8.2.2. Debian 13: add the trixie-backports source as in the [Dockerfile](#offline-hosts-and-docker), then `apt install -t trixie-backports qemu-system qemu-utils` gives QEMU 11. For memory snapshots and saved instances with an older QEMU, build QEMU 11.0 or later from its [source release](https://www.qemu.org/download/#source) and set `EXEC_SANDBOX_QEMU_BIN_X86` or `EXEC_SANDBOX_QEMU_BIN_ARM` to the binary.

To run QEMU as its own user, with cgroup limits and namespaces, see [Linux host setup](#linux-host-setup).

## Quick start

The first run downloads the VM images ([How images download](#how-images-download)). Run the other Python examples in an `async def` function, as `main()` at the top. An example that does not open `scheduler` or `session` uses those of an earlier example.

`sbx` comes with the [`cli` extra](#install-the-package).

```bash
sbx run 'print("Hello from sandbox")'                                  # Python
sbx run -l javascript 'console.log("Hello from sandbox")'              # JavaScript
sbx run script.py                                                      # A file: the extension gives the language (TypeScript: -l javascript)
echo 'print(1)' | sbx run -                                            # Code from stdin
sbx run -c 'print(1)' -c 'print(2)'                                    # Several sources: each in its own VM, at the same time
sbx run -p pandas==3.0.1 'import pandas; print(pandas.__version__)'    # With packages
sbx run --network --allow-domain api.example.com fetch_data.py         # Network, with an allow-list
sbx run --instance my-vm -c 'x = 41'                                   # Keep the VM state (Saved instances)
sbx run --instance my-vm -c 'print(x + 1)'                             # 42
```

## Sessions

`scheduler.new(spec)` starts a VM from a spec (a [`VmSpec`](#vmspec)) and returns its session. The session keeps variables, imports, files and background processes between `exec()` calls, until `close()` destroys the VM. The calls of one session run one at a time, in order. To run code at the same time, use several sessions (for example with `asyncio.gather`).

- **JavaScript and shell.** JavaScript sessions (also TypeScript) keep variables and functions, and can use top-level `await`. Shell sessions (`raw`, Bash) keep environment variables, the working folder and functions.
- **Output.** `exec()` returns what the code writes to stdout and stderr. To get a value, print it with `print()` or `console.log()`: a last expression alone prints nothing.
- **Environment variables.** `await session.exec(code, env_vars={"API_KEY": key})` sets them for one call ([Limits](#limits)).
- **Idle timeout.** A session closes after 300 s with no call (`session_idle_timeout_seconds` in [SchedulerConfig](#schedulerconfig)). For one session, pass `idle_timeout_seconds` (10-3600) to `new()` or `reuse()`.
- **Live output.** To get the output while the code runs, pass `on_stdout` and `on_stderr` to `exec()`: `await session.exec(code, on_stdout=lambda chunk: print(chunk, end=""))`. To get the boot log of the VM, pass `on_boot_log` to `new()`; the VM then always does a cold boot (no [warm pool](#warm-pool), no memory snapshot). Keep each callback short: a slow callback blocks the event loop.

### Exit codes and timeouts

| `exit_code` | Meaning |
|-------------|---------|
| `0` | Success |
| `-1` | Timeout (`timeout_seconds` of `exec()`) |
| `129-255` | Usually: signal N (exit code - 128) stopped the code (137 = SIGKILL, 139 = SIGSEGV) |
| Other | The program failed |

Infrastructure failures [raise an error](#errors-and-recovery) and return no result.

### What closes a session

- **Stays open, state kept:** an exception, a syntax error, `sys.exit(n)`, and `InvalidInputError`.
- **Stays open, the next `exec()` runs in a new REPL:** a timeout (-1), a signal other than SIGKILL (128 + signal), and `os._exit(n)`.
- **Closes, state lost:** exit code 137 (for example out of memory, SIGKILL or `sys.exit(137)`), during or between calls; a cancelled call, for example under `asyncio.timeout()`; a VM communication failure; a QEMU stop; a full host disk. After a 137 between two calls, the next `exec()` raises `TransientError` (`GUEST_UNAVAILABLE`); after a full host disk, the next call raises `TransientError` (`LOCAL_DISK`). Later calls raise `SessionClosedError`.
- **Other errors:** in `exec()`, they close the session. For the file calls and `save()`, see their docstrings.

### Use with an AI agent

Give each agent conversation its own session. After each `exec()`, return `result.stdout`, `result.stderr` and `result.exit_code` to the model. For a [`SandboxError`](#errors-and-recovery), return its `code`, `message` and `hint`. When [`session.closed`](#what-closes-a-session) is true, open a new session. To keep the state past the idle timeout, or to continue on another host, call `save()` after each turn and `reuse()` at the next one ([Saved instances](#saved-instances)).

## Files

Write files into the VM and read them back, up to 500 MiB each. Paths are relative to `/home/user`, where your code runs; `write_file()` makes missing folders.

```python
from pathlib import Path

await session.write_file("input.csv", b"name,score\nAlice,95")  # From bytes, a local Path or an IO[bytes] stream
await session.write_file("run.sh", Path("./run.sh"), make_executable=True)  # Mode 0755 (default 0644)
await session.exec("open('output.csv', 'w').write(open('input.csv').read().upper())")
await session.read_file("output.csv", destination=Path("./output.csv"))  # To a local Path or an IO[bytes] stream
for f in await session.list_files(""):  # "" is /home/user
    print(f.name, f.is_dir, f.size)
```

```bash
sbx run --upload ./local.csv:input.csv --download output.csv:./result.csv -c "open('output.csv','w').write(open('input.csv').read().upper())"
```

## Packages

Set `packages` in the spec. The first VM of a spec installs the packages and caches the result; later VMs of that spec start from the cache ([Snapshot cache](#snapshot-cache)). Count and size limits: [Limits](#limits).

- Give each package a version: `VmSpec(language=Language.PYTHON, packages=("pandas==3.0.1",))`, `VmSpec(language=Language.JAVASCRIPT, packages=("lodash@4.17.21",))`. Other operators (`>=`, `~=`) pass too; `==` gives a stable cache entry.
- A package without a version, a bad name, a scoped npm name (`@scope/name`) or packages for `raw` raise `InvalidInputError` (`ARGUMENT_INVALID`).
- A package outside the allow-list (the top 10,000 of PyPI or npm) raises `InvalidInputError` (`PACKAGE_NOT_ALLOWED`). To skip this check, set `enable_package_validation=False` (`sbx run --no-validation`).
- Python packages install into Python 3.14 on musl with no build step: use packages with pure-Python or musllinux wheels.
- The install reaches PyPI or npm with any network setting of the spec, also when the network is off.

## Network

### Outbound access

`allow_network=True` turns on outbound access. `allowed_domains` then sets what the guest can reach:

- `None` (default): HTTPS to the package registries of the language (python: `pypi.org`, `files.pythonhosted.org`; javascript: `registry.npmjs.org`). `raw` reaches every destination.
- `()` (empty): every destination.
- A list of domains, such as `("httpbin.org",)`: HTTPS to these domains and their subdomains (`example.com` also allows `api.example.com`).

Here, HTTPS means TLS on TCP port 443.

### Port forwarding

```python
from exec_sandbox import Language, PortMapping, VmSpec

# Guest port 8080 on host port 3000
spec = VmSpec(language=Language.PYTHON, expose_ports=(PortMapping(internal=8080, external=3000),))
async with await scheduler.new(spec) as session:
    print(session.exposed_ports[0].url)  # http://127.0.0.1:3000
```

- A fixed host port must be 1024-65535. An int in place of a `PortMapping` (`expose_ports=(8080,)`) is the guest port: the OS picks the host port. `protocol` is `"tcp"` (default) or `"udp"`.
- Ports bind to 127.0.0.1. For access from other machines, put a reverse proxy on the host.
- Port forwarding works without `allow_network`; all outbound TCP and UDP then stays blocked.
- After `reuse()`, the ports open again: a fixed host port must be free on this host, and a dynamic one can change (read `exposed_ports` again).

## Guest environment

Pre-built images from [GitHub Releases](https://github.com/dualeai/exec-sandbox/releases), all based on Alpine Linux (musl libc):

| Image | Runtime | Package manager | Size |
|-------|---------|-----------------|------|
| `python-3.14-base` | Python 3.14 ([python-build-standalone](https://github.com/astral-sh/python-build-standalone), musl), cloudpickle 3.1.2 | uv 0.13 | ~75 MB |
| `node-1.4-base` | Bun 1.4 | bun | ~71 MB |
| `raw-base` | GNU Bash | None | ~17 MB |

All images include `bash`; the GNU `coreutils`, `grep` (PCRE with `-P`), `findutils`, `sed`, `gawk` and `diffutils`; and `git`, `curl`, `jq`, `openssl`, `patch`, `less`, `make`, `tree`, `tar`, `gzip`, `unzip` and `file`.

- **Python.** Set `packages` in the spec ([Packages](#packages)). To install one at run time, with the network on, run `uv pip install --target /home/user/site-packages <package>`, then call `importlib.invalidate_caches()` before the import. `multiprocessing.Pool` works, also with functions, lambdas and closures defined in the REPL. For CPU-bound work, set `VmSpec(cpu_cores=N)` or use several sessions.
- **JavaScript.** Bun, compatible with Node.js, runs JavaScript and TypeScript with no build step. For JSX, put the code in a `.jsx` or `.tsx` file and run it with `bun run`. Use `bun install` for packages.
- **Shell (raw).** Code that starts with `#!` runs as a script file in its own process: its variables and working folder do not stay for the next call.

### Memory and file systems

`memory_mb` holds the kernel (about 20 MB), your processes and the files in the tmpfs mounts.

| Mount | Size | Purpose |
|---|---|---|
| `/` | — | System files, read-only |
| `/home/user` | `VmSpec.disk_mb` (host disk, not RAM) | Writable home folder (ext4, nosuid, nodev) |
| `/tmp` | 50% of RAM | Temp files |
| `/dev/shm` | 40% of RAM | POSIX shared memory |

Compressed swap lets code use up to 40% more than `memory_mb`. Code that needs more ends with exit code 137, and the session closes.

## Saved instances

`save()` writes the state of a VM (RAM, processes, files in `/home/user`), [encrypted](#storage-and-encryption), to the instance store. `reuse()` continues it later in a new VM, on any worker (a process that runs a `Scheduler`) of the same [host kind](#rules-for-save-and-reuse). Each worker needs:

- QEMU 11.0 or later ([Install QEMU](#install-qemu)).
- An instance store: `instance_store="local"` or `"s3"` ([Choose a store](#choose-a-store)).
- A keyring: set `EXEC_SANDBOX_INSTANCE_KEYRING`, or pass `instance_keyring=` in code ([Encryption keys](#encryption-keys)).

```python
import os

from exec_sandbox import Language, Scheduler, SchedulerConfig, VmSpec

KEYRING = os.environ["MY_KEYRING"]  # from your secret store (Encryption keys)
config = SchedulerConfig(instance_store="local", instance_keyring=KEYRING)  # "s3": workers on several hosts
async with Scheduler(config) as scheduler:
    async with await scheduler.new(VmSpec(language=Language.PYTHON)) as session:
        await session.exec("x = 41")
        ref = await session.save()  # InstanceRef(instance_id=..., generation=1)
    async with await scheduler.reuse(ref.instance_id) as session:  # Later, with the same keyring
        result = await session.exec("x += 1; print(x)")
        print(result.stdout)  # 42
        await session.save()  # generation 2
```

`save()` keeps the VM running. Errors and what to do: [Errors of saved instances](#errors-of-saved-instances).

### Choose a store

The `local` store (`instance_store="local"`) is a folder on this host: use it when all workers run on this host. For the `s3` store, set up the bucket ([Set up the S3 bucket](#set-up-the-s3-bucket)), then give every worker the same config: `SchedulerConfig(instance_store="s3", s3_bucket="my-bucket")`. At start, the `Scheduler` checks the bucket and logs "Instance store ready" with its key ids.

### Encryption keys

Make a key with `python3 -c "import base64, secrets; print(base64.b64encode(secrets.token_bytes(32)).decode())"`. The keyring is a comma-separated list of keys, newest first: the first key encrypts new saves, the others open older instances. Keep the keyring in your secret store, and give every worker the same keyring. Keep every key that saved an instance: without it, `reuse()` raises `ConfigError` (`INSTANCE_KEY_MISSING`). To change keys: [Key rotation](#key-rotation).

### Rules for save and reuse

- **One writer.** `save()` fails with `INSTANCE_CONFLICT` if another save of the instance was stored since this session loaded or last saved it. The session stays open: [save it under a new id](#save-under-a-new-id) to keep its work, or close it. If two requests can reach one instance at the same time, use your own lock.
- **Spec and network.** `reuse()` keeps the spec of the instance and the allowed domains of its last save (`describe_instance(id).egress_domains`; empty: all).
- **Save before `close()`.** `close()`, the idle timeout and the end of the `Scheduler` block never save. After a `save()` or a `reuse()`, `close()` warns with `InstanceNotSavedWarning` if `exec()` or `write_file()` ran after the last save.
- **Host kind.** An instance loads on a worker that has:
  - the same CPU architecture, accelerator (`kvm`, `hvf` or `tcg`) and guest CPU model;
  - on ARM with KVM or HVF, the same host CPU;
  - the same guest clock rate (x86 KVM with TSC scaling takes any rate);
  - a QEMU that has the saved machine type (for example `virt-11.1`) and accepts the saved state;
  - a release that can load the instance ([Upgrades](#upgrades)).

  Other workers raise [`RouteError`](#error-classes). Its `required` field gives the values.
- **After `reuse()`.** The network connections that were open at the save are closed.

### Instance ids

To choose the id, pass it to `new()`: `scheduler.new(spec, instance_id="user-42")`. An id has 1 to 64 lowercase letters, digits, `.`, `_` or `-`, and starts with a letter or digit. If the id exists, the first save to it fails with `INSTANCE_CONFLICT`. Without an id, the first save makes a random one (`ref.instance_id`).

### Save under a new id

`session.save(instance_id="run-17")` saves the VM as generation 1 of a new instance. The later saves of the session go to that instance (`session.instance`). The earlier instance stays as its last save left it.

To start many sessions from one save, call `reuse()` on the same instance once for each session. Give each session its own id at its first save:

```python
checkpoint = await session.save()  # the save to start from
sessions = [await scheduler.reuse(checkpoint.instance_id) for _ in range(3)]
for n, s in enumerate(sessions):
    await s.exec(f"x = {n}")
    await s.save(instance_id=f"attempt-{n}")  # checkpoint is unchanged
```

### Random values in VMs from one save

In each VM that starts from the same save:

- **New values from the first `exec()`:** the kernel source (`os.urandom`, `/dev/urandom`), Python `ssl` and `random`, JavaScript `crypto`, `node:crypto` and `Math.random`, and bash `$RANDOM`. To repeat a seeded Python run, call `random.seed(n)` after `reuse()`.
- **Same as the save:** values made before the save, programs started before the save, and generator objects such as `random.Random()` and NumPy generators. Seed these again in each VM.
- **Bun:** make keys with the `Sync` functions of `node:crypto`. Callback and promise functions (such as `generateKeyPair`, `generatePrime` and `crypto.subtle`), TLS, `fetch` and Workers can give the same values in each VM.

### List, describe and delete instances

`list_instances()` can give an id with no saved state (a first save or a delete that did not finish): `describe_instance()` then raises `INSTANCE_NOT_FOUND`, and `delete_instance()` removes what is left.

```python
async for instance_id in scheduler.list_instances():
    info = await scheduler.describe_instance(instance_id)  # InstanceInfo
deleted = await scheduler.delete_instance("user-42")  # True if it existed
```

To list, describe and delete instances without a `Scheduler`, open the store with `instance_admin`. It needs no QEMU and no VM images, so a cleanup job can run on any host:

```python
from exec_sandbox import SchedulerConfig, instance_admin

async with instance_admin(SchedulerConfig(instance_store="s3", s3_bucket="my-bucket")) as admin:
    async for instance_id in admin.list_ids():
        info = await admin.describe(instance_id)
```

### Use instances from the command line

`sbx run --instance ID` continues the instance `ID`, or makes it when it does not exist. `sbx run --help` tells what a run saves and which options the instance fixes.

```bash
sbx run --instance my-vm -c 'x = 41'            # Created instance my-vm, generation 1
sbx run --instance my-vm -c 'x += 1; print(x)'  # 42, then: Saved instance my-vm, generation 2
sbx instance list                               # The instance ids
sbx instance describe my-vm                     # Its InstanceInfo, as JSON
sbx instance keys                               # The keyring's key ids, newest first
sbx instance check my-vm                        # Can this worker continue it?
sbx worker describe                             # This worker's WorkerFacts, as JSON
sbx instance rm my-vm other-vm                  # Delete instances
```

- **Store.** `sbx` reads the environment variables of [SchedulerConfig](#schedulerconfig) and uses the local store by default. For S3, set `EXEC_SANDBOX_INSTANCE_STORE=s3`, `EXEC_SANDBOX_S3_BUCKET` and `EXEC_SANDBOX_INSTANCE_KEYRING`.
- **Key.** Set `EXEC_SANDBOX_INSTANCE_KEYRING` on a host with no OS credential store, such as a server or a container. Without it, for the local store, `sbx` makes a key at its first use and keeps it in the OS credential store, entry `exec-sandbox` / `instance-keyring`. Back it up with `keyring get exec-sandbox instance-keyring` and restore it with `keyring set exec-sandbox instance-keyring`. In code, pass `instance_keyring=keyring.get_password("exec-sandbox", "instance-keyring")`.
- **Two runs at once.** If two runs save at the same time, the second one exits with 125 (`INSTANCE_CONFLICT`): its output stays, its state is not saved.

## Linux host setup

Here, the service is your worker process, and your user is the account that runs it.

### Run QEMU as qemu-vm

For more isolation on Linux, exec-sandbox can run QEMU as an unprivileged `qemu-vm` user:

```bash
# Create the qemu-vm system user, add it to the kvm group, and add your user to its group
sudo useradd --system --no-create-home --shell /usr/sbin/nologin qemu-vm
sudo usermod -aG kvm qemu-vm
sudo usermod -aG qemu-vm $USER

# Let your user run commands as qemu-vm, and chown and rm as root, with no password
echo "$USER ALL=(qemu-vm) NOPASSWD: ALL" | sudo tee /etc/sudoers.d/qemu-vm
echo "$USER ALL=(root) NOPASSWD: $(command -v chown), $(command -v rm)" | sudo tee -a /etc/sudoers.d/qemu-vm
sudo chmod 0440 /etc/sudoers.d/qemu-vm

# setfacl gives qemu-vm access to the home disks and the L1 cache files
sudo apt install acl

# Log in again, or start a shell with the new group (for a service: sg qemu-vm -c '<command>')
newgrp qemu-vm

# Check: each line must print ok
sudo -n -k -u qemu-vm /bin/sh -c 'umask 007 && exec "$@"' qemu-vm true && echo ok
id -nG | grep -qw qemu-vm && echo ok
sudo -n -k -l chown >/dev/null && sudo -n -k -l rm >/dev/null && echo ok
# the group's members, and the accounts whose primary group it is: only qemu-vm and you
gid=$(getent group qemu-vm | cut -d: -f3); { getent group qemu-vm | cut -d: -f4 | tr , '\n'; awk -F: -v g="$gid" '$4 == g {print $1}' /etc/passwd; } | grep -vx -e '' -e qemu-vm -e "$(id -un)" | grep -q . || echo ok
```

- Give these sudo rights to your user only: `chown` and `rm` as root reach every file. A `(qemu-vm)` rule limited to some commands must allow `/bin/sh`.
- The service must run in the `qemu-vm` group (or as root), inside the cgroup v2 subtree of [Resource limits (cgroups)](#resource-limits-cgroups), on Linux 5.14 or later.
- exec-sandbox runs `chmod a+x` on the parent folders of its images, VM files and [L1 cache](#snapshot-cache) files, for example on `$HOME`.

Each worker checks this setup at its first `Scheduler` start. If a check fails, its VMs run QEMU as your user, and a warning names the failed check.

### Resource limits (cgroups)

cgroup limits (layer 6 of [Isolation layers](#isolation-layers)) need a cgroup v2 subtree that your user owns, and your service must start inside it. Run these commands after each boot:

```bash
sudo mkdir -p /sys/fs/cgroup/code-exec/service
echo "+memory +cpu +pids" | sudo tee /sys/fs/cgroup/cgroup.subtree_control
echo "+memory +cpu +pids" | sudo tee /sys/fs/cgroup/code-exec/cgroup.subtree_control
sudo chown -R "$USER": /sys/fs/cgroup/code-exec
echo $$ | sudo tee /sys/fs/cgroup/code-exec/service/cgroup.procs   # then start the service from this shell

# Check, in the shell that starts the service: ok means a VM cgroup works
d=/sys/fs/cgroup/code-exec/check-$$; mkdir "$d" && sh -c 'echo 0 > "$1/cgroup.procs"' sh "$d" 2>/dev/null && test -e "$d/cgroup.kill" && echo ok; rmdir "$d"
```

Give your service cgroup a name other than `exec-sandbox`, `exec-sandbox-probe`, `exec-sandbox-watcher`, `warm-pool` or `l1-cache`: exec-sandbox uses these names. Without this setup, exec-sandbox logs "cgroup v2 unavailable, resource limits disabled" and limits each VM with `ulimit`.

### Namespaces and setpriv

Namespaces (layer 7 of [Isolation layers](#isolation-layers)) need a service that runs as root or with `CAP_SYS_ADMIN`, and `/usr/bin/unshare` from util-linux 2.32 or later. Check as your user: `/usr/bin/unshare --pid --fork --kill-child=SIGKILL -- /usr/bin/true && echo ok`. Else exec-sandbox logs "unshare unavailable" or "unshare probe failed" and starts QEMU without namespaces.

`setpriv --pdeathsig` (util-linux 2.33 or later) makes the helper processes end with the service. Check: `setpriv --pdeathsig KILL -- /bin/sh -c : && echo ok`. Without it, exec-sandbox logs "setpriv --pdeathsig unavailable" and starts the helper processes more slowly when the service uses much memory.

### L1 snapshot saves

- In a container, give `/dev/shm` room for the VM RAM of all L1 snapshot saves that run at the same time, with `docker run --shm-size` (default 64 MB). Else the saves are slower.
- For a service that runs as a regular user (uid 1000 or more), run `loginctl enable-linger <user>`, or set `RemoveIPC=no` in `/etc/systemd/logind.conf`. Else an L1 snapshot save can fail when the last login session of that user ends.

### sysctl and ulimit

At start, the `Scheduler` logs a warning for each limit below its recommended value. Set:

```bash
sudo sysctl -w vm.overcommit_memory=1 vm.max_map_count=262144 kernel.threads-max=120000  # keep them in /etc/sysctl.d/
ulimit -n 65536; ulimit -u 65536   # hard limits (systemd: LimitNOFILE, LimitNPROC; else /etc/security/limits.conf)
docker run --pids-limit=-1 ...     # container PID limit (systemd: TasksMax=infinity)
```

## VM images and offline use

exec-sandbox downloads its assets (the VM images and the gvproxy-wrapper binary) from GitHub Releases at first use.

### How images download

Each `Scheduler` start uses the first folder that holds the kernel and the initramfs:

1. `images_dir` (or `EXEC_SANDBOX_IMAGES_DIR`).
2. `images/dist/` in a clone of the repository.
3. The download cache ([Where files go](#where-files-go)).

exec-sandbox downloads a missing image from the GitHub release of this version (`v{__version__}`). With `auto_download_assets=False` or `EXEC_SANDBOX_OFFLINE=1`, a missing image raises `ConfigError` (`ASSET_NOT_FOUND`). Set `GITHUB_TOKEN` for a higher GitHub API rate limit.

### Offline hosts and Docker

`sbx prefetch` downloads the assets of this release before use; run it again after each upgrade:

```bash
sbx prefetch                    # All assets for this architecture
sbx prefetch --arch aarch64     # Assets of another architecture
```

```dockerfile
FROM ghcr.io/astral-sh/uv:python3.12-trixie
# QEMU 11 from Debian backports (qemu-system-arm on arm64)
RUN echo "deb http://deb.debian.org/debian trixie-backports main" > /etc/apt/sources.list.d/backports.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends -t trixie-backports qemu-system-x86 qemu-utils \
    && rm -rf /var/lib/apt/lists/*
RUN uv pip install --system "exec-sandbox[cli]"
RUN sbx prefetch -q
ENV EXEC_SANDBOX_OFFLINE=1
# A spec with packages needs PyPI or npm for its first build.
# Run as root, like sbx prefetch, with --device /dev/kvm.
```

Other container settings: `--shm-size` ([L1 snapshot saves](#l1-snapshot-saves)), `--pids-limit=-1` ([sysctl and ulimit](#sysctl-and-ulimit)), and the sticky bit on a shared volume ([Where files go](#where-files-go)).

## Performance

### Snapshot cache

A new VM comes from the first source that has it (times with KVM or HVF):

| Source | Start time |
|--------|------------|
| Warm pool | Under 1 ms |
| L1 memory snapshot (a spec that ran before) | About 50-60 ms |
| L2 disk snapshot (packages already installed) | About 200 ms boot, then 0.2-0.7 s REPL start |
| L3 snapshot cache (L2 from S3) | Download, then as L2 |
| Cold boot | As L2, plus the package install |

L3 shares L2 entries between hosts through S3: set `s3_bucket` and [set up the bucket](#set-up-the-s3-bucket).

### Warm pool

Set `warm_pool_size` to keep that many VMs ready for each language. The warm pool serves `VmSpec(language=...)` with no other field; other specs start from the [Snapshot cache](#snapshot-cache).

```python
async with Scheduler(SchedulerConfig(warm_pool_size=1)) as scheduler:
    await scheduler.wait_pool_ready()  # Waits until the pool is full, 120 s at most
    async with await scheduler.new(VmSpec(language=Language.PYTHON)) as session:  # From the warm pool
        ...
```

Each warm-pool VM takes 272 MB of the memory budget: `warm_pool_size=5` takes about 4.1 GB (5 VMs × 3 languages).

### Many VMs per host

Admission starts a VM when it fits the memory, CPU and disk budgets of the host, with 5x memory overcommit by default ([SchedulerConfig](#schedulerconfig)). Keep the default ratios and add hosts for more VMs. To tune them for hardware other than a 16-vCPU KVM host, run `make bench-optimizer` in a clone of the repository ([Contributing](#contributing)). On Linux, also set the [sysctl and ulimit](#sysctl-and-ulimit) values.

Use one `Scheduler` per process: admission counts only the VMs of its `Scheduler`. To run several workers on one host, give each one its share with `EXEC_SANDBOX_HOST_MEMORY_MB` and `EXEC_SANDBOX_HOST_CPU_COUNT`.

These save host memory:

- Linux: KSM merges equal pages when the host runs it (`echo 1 | sudo tee /sys/kernel/mm/ksm/run`).
- Linux with cgroups v2 and host swap (zswap or zram): exec-sandbox moves idle warm-pool VMs to swap.

## Caches and disk use

### Where files go

The cache folder (`<cache dir>`) is `~/Library/Caches/exec-sandbox/` on macOS and `~/.cache/exec-sandbox/` on Linux (or `$XDG_CACHE_HOME/exec-sandbox/` when that is an absolute path). It holds:

- `v<version>/`: the download cache (VM images and gvproxy-wrapper)
- `memory-snapshots/` (L1) and `disk-snapshots/` (L2)
- `home-disks/`: the home disks of running VMs
- `instance-assets/`: guest images from the instance store

`EXEC_SANDBOX_CACHE_DIR` moves all of them. With `EXEC_SANDBOX_CACHE_DIR`, delete the top-level files of that folder at each upgrade. Use one cache folder per host. Put the home disk folder and the L1 cache on a disk, not on tmpfs (`/tmp` on many Linux hosts).

Folder rules: `instance_store_dir` (mode 0700) and `EXEC_SANDBOX_HOME_DISK_DIR` (group and others cannot write) must be folders of your user with no ACL entry; exec-sandbox makes `instance_store_dir` when it is missing. Only root and your user may write to the parent folders of `instance_store_dir`, of each cache folder and of `EXEC_SANDBOX_HOME_DISK_DIR`. A sticky parent folder, such as `/tmp`, passes. For a root volume that others can write, such as a Kubernetes `emptyDir`, set the sticky bit (`chmod +t`) as root, for example in an init container.

### Clean up

exec-sandbox removes the least recently used L1, L2 and `instance-assets/` entries when the disk is full or a new home disk needs the space. When no `Scheduler` runs, you can delete L1 and L2 entries, old `v<version>` image folders and the files in `instance-assets/`.

## Instance store operations

### Set up the S3 bucket

`<prefix>` below is `s3_instance_prefix` (default `instances/`); it must not overlap `s3_snapshot_prefix`.

- **Conditional writes.** The store must support `If-None-Match` and `If-Match` on PUT: AWS S3, Cloudflare R2, MinIO and Ceph RGW 19.2.7 or later do.
- **Credentials.** The standard AWS chain (`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, `AWS_PROFILE`, `~/.aws/credentials`, or the machine role). For R2, MinIO or Ceph RGW, set `s3_endpoint_url`.
- **L3 cache.** `s3_bucket` also turns on the L3 snapshot cache ([Snapshot cache](#snapshot-cache)) in the same bucket, with keys under `s3_snapshot_prefix`. Give the workers `s3:GetObject`, `s3:PutObject`, `s3:PutObjectTagging` and `s3:AbortMultipartUpload` on `<s3_snapshot_prefix>*` (else each new L2 entry logs a warning). Add two lifecycle rules on that prefix: one that expires objects (uploads have the tag `ttl_days=14`), and `AbortIncompleteMultipartUpload` (1 day).
- **Permissions.** Policy for `instances/`:

  ```json
  {
    "Version": "2012-10-17",
    "Statement": [
      {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload"], "Resource": "arn:aws:s3:::my-bucket/instances/*"},
      {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::my-bucket"}
    ]
  }
  ```

- **Lifecycle rules.** With the default prefix, `<prefix>s/` is `instances/s/`.
  - `AbortIncompleteMultipartUpload` (1 day) on `<prefix>`.
  - An expiration of 1 day on `<prefix>probe/`.
  - To remove unused instances: an expiration of X days on `<prefix>s/` ([Expiration](#expiration)). Without it, instances stay until `delete_instance()`.
  - No expiration on `<prefix>assets/`: all instances share these guest images.
- **Unused guest images.** Delete an image in `<prefix>assets/` only when no instance uses it: `instance_admin` gives `list_assets()`, `delete_asset(digest)`, and `describe(id).guest` for each instance. Keep every image while an instance has an [`access`](#instanceref-and-instanceinfo) other than `"full"`. Also keep each image whose `LastModified` is within the duration of your longest save.
- **Versioning off.** With versioning, deleted instances still use storage. If versioning was on, suspend it and add a lifecycle rule that deletes noncurrent versions.
- **Instant-access storage class.** An archived object (S3 Glacier Flexible Retrieval or Deep Archive) fails the load with `ConfigError` (`INSTANCE_CONFIG`).
- **Write access.** Workers only: anyone who can write to the bucket can roll an instance back to an older save.

### Expiration

An expiration rule of X days on `<prefix>s/` deletes each object X days after its write (S3 can take 1-2 more days). Each save writes a full copy or a pack (the blocks that changed). A new full copy comes when the packs since the last one reach its size, after 64 packs, or after a key rotation. An instance stays loadable for at least X days after its **last full copy**.

So an instance saved at each request must be used at least every **X / (n + 1) days**, where n = min(full copy size / typical pack size, 64). Example: X = 30 days, a 45 MiB full copy and 1 MiB packs give n = 45: use the instance at least every 15 hours.

When an object is gone, `reuse()` fails with `INSTANCE_EXPIRED` (`action == "RECREATE"`). The next save of a session that is still open repairs the stored instance.

### Key rotation

An instance moves to the newest key at its next save. To rotate the key on all workers:

1. Add the [new key](#encryption-keys) at the end of `instance_keyring` on every worker (`OLD,NEW`).
2. When every worker has it, move it to the front (`NEW,OLD`).
3. Remove the old key when no instance uses it: for each id of `list_instances()`, `describe_instance(id).key_id` is not the old key's id. `sbx instance keys` (or `describe_worker().key_ids`) shows the key ids, newest first.

### Upgrades

- **QEMU.** A saved instance loads on the QEMU version of its save or a newer one. On x86, give workers the QEMU version of the save.
- **Releases.** A saved instance loads on other exec-sandbox releases. When a release cannot read an instance, `reuse()` raises `RouteError` (`INSTANCE_HOST_MISMATCH`) with an empty `required`. Load the instance on a worker of the release that `describe_instance(id).writer_release` or the error's `context["writer_release"]` names.

### Storage and encryption

- **Store.** Each instance holds its full copy and its packs (at most about twice the full copy) under `<prefix>s/<instance_id>/`.
- **Encryption.** The RAM, the home disk, the `VmSpec` and the host values use AES-256-GCM. Object names, ids, generations, key ids and the shared guest images stay unencrypted.
- **Worker disk.** Each open session of a saved instance, and each save and load, keeps its RAM and home disk unencrypted in the home disk folder until it ends.

## Configuration

### VmSpec

`VmSpec` says what a VM is made of. It is frozen and hashable: keep one spec per workload.

| Field | Default | Description |
|-------|---------|-------------|
| `language` | required | `Language.PYTHON`, `Language.JAVASCRIPT` or `Language.RAW` (shell). The strings `"python"`, `"javascript"` and `"raw"` also work |
| `memory_mb` | 192 | VM memory, 128 MB minimum. See [Memory and file systems](#memory-and-file-systems) |
| `cpu_cores` | 1 | Guest vCPUs |
| `disk_mb` | 1024 | Home disk size (`/home/user`, ext4), 128 MB minimum. Only written blocks use host disk |
| `packages` | `()` | Packages, each with a version (`"pandas==3.0.1"`, `"lodash@4.17.21"`). See [Packages](#packages) |
| `allow_network` | False | Outbound network access |
| `allowed_domains` | None | With `allow_network`: the domains the guest can reach. See [Outbound access](#outbound-access) |
| `expose_ports` | `()` | Guest ports to expose on the host (`PortMapping` or an int), at most 10. See [Port forwarding](#port-forwarding) |

### SchedulerConfig

Settings for all VMs of a `Scheduler`: `Scheduler(SchedulerConfig(warm_pool_size=1))`. A field that you do not set in code reads the variable in its Env var column. An invalid variable fails the `Scheduler` start with `ConfigError` (`SETTING_INVALID`).

| Field | Default | Env var | Description |
|-------|---------|---------|-------------|
| **Sessions and warm pool** | | | |
| `warm_pool_size` | 0 | — | Warm-pool VMs per language ([Warm pool](#warm-pool)). 0: no warm pool |
| `default_timeout_seconds` | 30 | — | Execution timeout (1-300 s) |
| `session_idle_timeout_seconds` | 300 | — | Close a session after this long without a call (10-3600 s) |
| **Admission** | | | |
| `memory_overcommit_ratio` | 5.0 | `EXEC_SANDBOX_MEMORY_OVERCOMMIT_RATIO` | 1.0-10.0. Budget = host memory × (1 - reserve) × ratio |
| `cpu_overcommit_ratio` | 2.0 | `EXEC_SANDBOX_CPU_OVERCOMMIT_RATIO` | 1.0-20.0. Budget = (host CPUs - reserve) × ratio |
| `disk_overcommit_ratio` | 4.0 | `EXEC_SANDBOX_DISK_OVERCOMMIT_RATIO` | 1.0-64.0. Each VM reserves the unwritten part of its `disk_mb` / ratio |
| `host_memory_reserve_ratio` | 0.08 | `EXEC_SANDBOX_HOST_MEMORY_RESERVE_RATIO` | Fraction of host memory kept for the OS (0.01-0.5) |
| `host_cpu_reserve_cores` | 0.5 | `EXEC_SANDBOX_HOST_CPU_RESERVE_CORES` | CPU cores kept for host processes (0.0-16.0) |
| **Packages** | | | |
| `enable_package_validation` | True | — | Check packages against the allow-list ([Packages](#packages)) |
| **Images and caches** | | | |
| `images_dir` | None | `EXEC_SANDBOX_IMAGES_DIR` | Folder of the VM images. None: found automatically ([How images download](#how-images-download)) |
| `auto_download_assets` | True | — | Download missing VM images from GitHub Releases |
| `disk_snapshot_cache_dir` | `<cache dir>/disk-snapshots/` | `EXEC_SANDBOX_DISK_SNAPSHOT_CACHE_DIR` | L2 cache folder ([Where files go](#where-files-go)) |
| `memory_snapshot_cache_dir` | `<cache dir>/memory-snapshots/` | `EXEC_SANDBOX_MEMORY_SNAPSHOT_CACHE_DIR` | L1 cache folder |
| **S3** | | | |
| `s3_bucket` | None | `EXEC_SANDBOX_S3_BUCKET` | Bucket of the L3 snapshot cache and of the `s3` instance store |
| `s3_region` | us-east-1 | `EXEC_SANDBOX_S3_REGION` | AWS region |
| `s3_endpoint_url` | None | `EXEC_SANDBOX_S3_ENDPOINT_URL` | S3-compatible endpoint (R2, MinIO, Ceph RGW); None for AWS |
| `s3_snapshot_prefix` | snapshots/ | `EXEC_SANDBOX_S3_SNAPSHOT_PREFIX` | Key prefix of the L3 snapshot cache |
| `s3_instance_prefix` | instances/ | `EXEC_SANDBOX_S3_INSTANCE_PREFIX` | Key prefix of saved instances ([Set up the S3 bucket](#set-up-the-s3-bucket)) |
| `max_concurrent_s3_uploads` | 128 | `EXEC_SANDBOX_MAX_CONCURRENT_S3_UPLOADS` | Max concurrent background S3 uploads (1 or more) |
| **Saved instances** | | | |
| `instance_store` | None | `EXEC_SANDBOX_INSTANCE_STORE` | `s3` (`s3_bucket`, `s3` extra) or `local` (`instance_store_dir`, `cli` or `s3` extra). `None` set in code turns saved instances off |
| `instance_store_dir` | User data folder | `EXEC_SANDBOX_INSTANCE_STORE_DIR` | Root of the `local` store. macOS: `~/Library/Application Support/exec-sandbox/instances/`. Linux: `~/.local/share/exec-sandbox/instances/` (under `$XDG_DATA_HOME` when it is an absolute path). Folder rules: [Where files go](#where-files-go) |
| `instance_keyring` | None | `EXEC_SANDBOX_INSTANCE_KEYRING` | Required with `instance_store`: comma-separated base64 32-byte keys, newest first. Never logged or passed to child processes |

### Environment variables

Variables that are not `SchedulerConfig` fields:

| Variable | Default | Description |
|----------|---------|-------------|
| `EXEC_SANDBOX_CACHE_DIR` | OS cache folder | Root of the cache folders ([Where files go](#where-files-go)) |
| `EXEC_SANDBOX_HOME_DISK_DIR` | `<cache dir>/home-disks` | Home disks of running VMs, and work files of `save()` and `reuse()`. Folder rules: [Where files go](#where-files-go) |
| `EXEC_SANDBOX_INSTANCE_ASSET_DIR` | `<cache dir>/instance-assets` | Guest images downloaded from the instance store |
| `EXEC_SANDBOX_DISK_FREE_FLOOR_MB` | 1024 | Free space that admission keeps on the disk of the home disk folder |
| `EXEC_SANDBOX_AVAILABLE_MEMORY_FLOOR_MB` | 0 | Available host memory that admission keeps free |
| `EXEC_SANDBOX_HOST_MEMORY_MB`, `EXEC_SANDBOX_HOST_CPU_COUNT` | detected (the cgroup limit, else the host) | Host size for the admission budgets ([Many VMs per host](#many-vms-per-host)) |
| `EXEC_SANDBOX_QEMU_BIN_X86`, `EXEC_SANDBOX_QEMU_BIN_ARM` | `/usr/bin/qemu-system-x86_64`, `/usr/bin/qemu-system-aarch64` | QEMU binary ([Install QEMU](#install-qemu)) |
| `EXEC_SANDBOX_FORCE_EMULATION` | false | Use TCG even when KVM or HVF is available |
| `EXEC_SANDBOX_SNAPSHOT_CACHE_TTL_DAYS` | 14 | Value of the `ttl_days` tag on L3 uploads |
| `EXEC_SANDBOX_OFFLINE` | unset | `1`: never download assets (a missing asset fails) |
| `EXEC_SANDBOX_ASSET_VERSION` | unset | Use the assets of this release version |
| `EXEC_SANDBOX_LOG_LEVEL` | unset | Level of the `exec_sandbox` logger (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `GITHUB_TOKEN` | unset | Sent to the GitHub API for asset downloads (higher rate limit) |

### Logs

The library logs to the `exec_sandbox` logger and adds no handler. `configure_logging(level="INFO")` adds a stderr handler (the CLI does this). `EXEC_SANDBOX_LOG_LEVEL` sets the level.

## API reference

The docstring of each method (`help(Scheduler.new)`) lists its errors.

### Scheduler

| Member | Description |
|--------|-------------|
| `Scheduler(config=None)` | Use as `async with Scheduler(config) as scheduler:`; `None` uses the defaults ([SchedulerConfig](#schedulerconfig)) |
| `new(spec, *, idle_timeout_seconds=None, on_boot_log=None, instance_id=None)` | Start a new VM; returns its `Session` ([Sessions](#sessions)) |
| `reuse(instance_id, *, idle_timeout_seconds=None)` | Start a VM from a saved instance; returns the `Session` that continues it ([Saved instances](#saved-instances)) |
| `check_reuse(instance_id)` | Run the checks of `reuse()` that come before its download, with no download and no VM; raises the same errors (`sbx instance check`) |
| `wait_pool_ready(timeout=120)` | Wait until the warm pool is full, or until `timeout` seconds pass ([Warm pool](#warm-pool)) |
| `describe_instance(instance_id)` | `InstanceInfo` of a saved instance ([List, describe and delete instances](#list-describe-and-delete-instances)) |
| `list_instances()` | Async iterator of the instance ids in the store |
| `delete_instance(instance_id)` | Delete a saved instance; `True` if it existed |
| `describe_worker()` | `WorkerFacts` of this worker ([WorkerFacts and RouteKey](#workerfacts-and-routekey)) |
| `config` | The `SchedulerConfig` as given in code, without the values that come only from `EXEC_SANDBOX_*` variables |

`instance_admin(config)` opens the instance store without a `Scheduler` ([List, describe and delete instances](#list-describe-and-delete-instances)): `describe(instance_id)`, `list_ids()` and `delete(instance_id)`, as the `Scheduler` methods above, and `list_assets()` and `delete_asset(digest)` for the guest images ([Set up the S3 bucket](#set-up-the-s3-bucket)).

### Session

| Member | Description |
|--------|-------------|
| `exec(code, *, timeout_seconds=None, env_vars=None, on_stdout=None, on_stderr=None)` | Run code; returns an `ExecutionResult`. `timeout_seconds` defaults to `default_timeout_seconds` ([Exit codes and timeouts](#exit-codes-and-timeouts)); `env_vars`: a dict ([Limits](#limits)) |
| `write_file(path, content, *, make_executable=False)` | Write a file from bytes, a local `Path` or an `IO[bytes]` stream ([Files](#files)) |
| `read_file(path, *, destination)` | Read a file to a local `Path` or an `IO[bytes]` stream |
| `list_files(path="")` | List a folder; returns `FileInfo` entries (`name`, `is_dir`, `size` in bytes, 0 for folders) |
| `save(*, instance_id=None)` | Save the VM state; returns an `InstanceRef`. `instance_id`: save under a new id and continue it ([Save under a new id](#save-under-a-new-id)) |
| `close()` | Destroy the VM; it never saves ([Rules for save and reuse](#rules-for-save-and-reuse)) |
| `spec` | `VmSpec`: what the VM is made of |
| `startup_timing` | `StartupTiming`: start times in ms, measured on the host, such as `total_ms`; `warm_pool_hit` and `l1_cache_hit` tell where the VM came from (`help(StartupTiming)`) |
| `exposed_ports` | `list[ExposedPort]`: `.internal`, `.external`, `.host`, `.protocol`, `.url` |
| `exec_count` | `int`: number of `exec()` calls that returned a result |
| `closed` | `bool`: the session is closed |
| `vm_id` | `str`: id of the VM |
| `instance` | `InstanceRef \| None`: the saved instance this session continues, set by `reuse()` and by each `save()` |

### ExecutionResult

| Field | Type | Description |
|-------|------|-------------|
| `stdout` | str | Output (at most 1 MB) |
| `stderr` | str | Errors (at most 100 KB) |
| `exit_code` | int | 0-255, or -1 for a timeout ([Exit codes and timeouts](#exit-codes-and-timeouts)) |
| `execution_time_ms` | int \| None | Run time that the VM reports |
| `external_cpu_time_ms` | int \| None | CPU time that the host measures |
| `external_memory_peak_mb` | int \| None | Peak memory that the host measures |
| `timing`, `spawn_ms`, `process_ms`, `external_cpu_nr_throttled` | `TimingBreakdown`, int \| None | Timing parts and CPU throttle events (`help(ExecutionResult)`) |

### InstanceRef and InstanceInfo

`save()` returns an `InstanceRef` (`instance_id`, `generation`); pass the id to `reuse()`. `describe_instance()` returns an `InstanceInfo`:

| Field | Type | Description |
|-------|------|-------------|
| `instance_id` | str | The instance id ([Instance ids](#instance-ids)) |
| `generation` | int | 1 after the first save; +1 for each later save |
| `recent_commits` | tuple[RecentCommit, ...] | The last saves (`generation`, `commit_id`), newest first, at most 16 |
| `key_id` | str | Id of the keyring key that protects the instance |
| `access` | `"full"`, `"other_release"` or `"no_key"` | `"full"`: this keyring and this release read it. `"other_release"`: another release wrote it; this release does not read it. `"no_key"`: this keyring does not have its key. `spec`, `host`, `guest` and `egress_domains` are None unless `access` is `"full"` |
| `writer_release` | str \| None | The exec-sandbox release of the last save (None when not known) |
| `spec` | VmSpec \| None | What the VM is made of |
| `host` | HostFacts \| None | The host of the last save |
| `guest` | GuestFacts \| None | From the first boot: the SHA-256 digests `base_image`, `packages_image` (None without packages), `kernel` and `initramfs`, and the clock rate `counter_hz` |
| `egress_domains` | tuple[str, ...] \| None | The domains the VM may reach with the network on, from its last save (empty: all) |

### WorkerFacts and RouteKey

`describe_worker()` returns the `WorkerFacts` of this worker: `values` (its value for each `RouteKey`) and `key_ids` (its key ids, newest first). `facts.satisfies(error.required)` is `True` when this worker can serve the call: each key of a non-empty `required` passes its rule (`RouteKey.rule`, a `RouteRule`). Rules: `equal`, the same value; `at_least`, not below; `contains`, the worker's set holds the value (a sorted list in JSON); `equal_or_any`, the same value, or `ROUTE_ANY` (`"any"`) for every value.

| Key | Rule | Value |
|-----|------|-------|
| `arch` | `equal` | `x86_64` or `aarch64` |
| `accelerator` | `equal` | `kvm`, `hvf` or `tcg` |
| `cpu_model` | `equal` | Guest CPU model (QEMU `-cpu` value) |
| `cpu_id` | `equal` | Host CPU of an ARM guest with KVM or HVF; absent on x86 and ARM TCG |
| `counter_hz` | `equal_or_any` | Guest clock rate in Hz, from its first boot; absent without an exact rate. A worker's `any`: x86 KVM with TSC scaling |
| `qemu_version` | `at_least` | `MAJOR.MINOR.PATCH`, compared part by part |
| `machine_type` | `contains` | QEMU machine type (`virt-11.1`, `microvm`) |
| `base_image` | `contains` | SHA-256 digest |
| `packages_image` | `contains` | SHA-256 digest |
| `memory_mb` | `at_least` | Whole MB; a worker's `null`: no limit |
| `cpu` | `at_least` | Cores, two decimals; a worker's `null`: no limit |

## CLI reference

`sbx ARGS...` is `sbx run ARGS...`. `sbx -V` shows the version. `exec-sandbox` is the same command as `sbx`. `sbx run --help` prints the options; the [Quick start](#quick-start) shows the common ones, and [Use instances from the command line](#use-instances-from-the-command-line) shows `--instance`.

### sbx exit codes

| Code | When |
|------|------|
| 0-255 | The exit code of the code ([Exit codes and timeouts](#exit-codes-and-timeouts)) |
| 2 | A usage error, or a `FIX_INPUT` or `FIX_CONFIG` error |
| 124 | The code timed out (with `--json`, `result.exit_code` stays -1), or the VM did not boot in time (`VM_BOOT_TIMEOUT`) |
| 125 | Other sandbox and instance errors |
| 130 | Ctrl+C (a second Ctrl+C stops the VMs at once) |

With several sources, the exit code is the first that applies: 2 if a source has a `FIX_INPUT` or `FIX_CONFIG` error, 124 if a source timed out, else the highest exit code of the sources.

`sbx instance` and `sbx worker describe` ([Use instances from the command line](#use-instances-from-the-command-line)) exit with 0 on success, else with 2, 125 or 130, as `sbx run`. `sbx instance check` exits with 1 when an instance fails. `sbx prefetch` ([Offline hosts and Docker](#offline-hosts-and-docker)) exits with 1 when a download fails.

### JSON output

| Sources | `--json` prints | Fields |
|---------|-----------------|--------|
| One | One object | `result` (`stdout`, `stderr`, `exit_code` and the timings), `startup`, `exposed_ports`, `instance` and `total_ms` |
| Several | An array of objects | `index`, `source`, `run` (the object above, or `null`), `error`, `code`, `action` and `exit_code` |

A single source whose start, upload or run raises an error prints no JSON: the error goes to stderr. After a failed download or save, the JSON comes first, then the error.

## Errors and recovery

Every run-time error is a `SandboxError`. It has an `action` (what to do next), a `code` (an `ErrorCode`), a `message`, a `hint`, an `instance_id` and a `context`. After a QEMU crash or a boot timeout, `context["console_log"]` holds the VM console. A bad value in `VmSpec`, `SchedulerConfig` or `PortMapping` raises pydantic's `ValidationError`.

Catch the class of each action that you handle:

```python
from exec_sandbox import (
    ErrorCode,
    InvalidInputError,
    Language,
    OutcomeUnknownError,
    SandboxError,
    TransientError,
    VmSpec,
)

try:
    async with await scheduler.new(VmSpec(language=Language.PYTHON)) as session:
        result = await session.exec("print('hello')", timeout_seconds=5)  # A timeout does not raise: exit_code -1
except InvalidInputError as e:  # FIX_INPUT: change the call
    if e.code is ErrorCode.PACKAGE_NOT_ALLOWED:
        ...
except TransientError:  # RETRY: the same call can succeed later
    ...
except OutcomeUnknownError:  # VERIFY: the code may have run
    ...
except SandboxError as e:  # The other actions
    print(f"{e.code} ({e.action}): {e}")
```

### Error classes

| Name | Action | When |
|------|--------|------|
| `SandboxError` | — | Base class (never raised itself) |
| `TransientError` | `RETRY` | The call did nothing you rely on (exec: the code was not sent). Repeat it a few times, with backoff, on this worker or another. If the session closed, redo its unsaved work on a new session first |
| `OutcomeUnknownError` | `VERIFY` | The code may have run, or a save's outcome is unknown, or another save was stored first. Check the state first |
| `SessionClosedError` | `RESTART` | [The session is closed](#what-closes-a-session). Open a new one with `new()` or `reuse()` |
| `InvalidInputError` | `FIX_INPUT` | The call is wrong, or the `Scheduler` cannot take it now. The session stays open |
| `ConfigError` | `FIX_CONFIG` | This worker's setup is wrong. Change it |
| `RouteError` | `ROUTE` | Another worker can serve the call: `required` gives the facts the call checked, `found` this worker's values ([WorkerFacts and RouteKey](#workerfacts-and-routekey)). An empty `required` names no worker: see [Upgrades](#upgrades) |
| `InstanceGoneError` | `RECREATE` | The saved instance is gone, expired or damaged. Start a new one |
| `InternalError` | `REPORT` | A bug or a broken host. Report it with the log |

`ErrorAction` names the 8 actions above, and `ErrorCode` names the codes ([Error codes](#error-codes)). `InstanceNotSavedWarning` is a warning, not an error ([Rules for save and reuse](#rules-for-save-and-reuse)).

### Errors of saved instances

| `action` (class) | Codes | Do this |
|------------------|-------|---------|
| `RETRY` (`TransientError`) | `INSTANCE_STORE_UNAVAILABLE`, `LOCAL_DISK` | Call again later. A failed save stored nothing. |
| `ROUTE` (`RouteError`) | `INSTANCE_HOST_MISMATCH` | Use a worker that satisfies `required` ([Upgrades](#upgrades)). Keep the instance. |
| `RECREATE` (`InstanceGoneError`) | `INSTANCE_NOT_FOUND`, `INSTANCE_EXPIRED`, `INSTANCE_INTEGRITY` | Start a new instance. To use the same id again, call `delete_instance(id)` first. |
| `VERIFY` (`OutcomeUnknownError`) | `INSTANCE_SAVE_OUTCOME_UNKNOWN` | The session stays open. The save was stored if `describe_instance(id).recent_commits` holds `error.context["commit_id"]`. A retry with the same `instance_id` stores no second copy. |
| `VERIFY` (`OutcomeUnknownError`) | `INSTANCE_CONFLICT` | After an unknown outcome, check `recent_commits` first. Else save the session under a new id to keep its work, or `reuse()` the instance and do the work again. If the id of a first save is taken, use another id. |
| `FIX_CONFIG` (`ConfigError`) | `INSTANCE_CONFIG`, `INSTANCE_KEY_MISSING`, `MIGRATION_UNSUPPORTED`, `IMAGE_DAMAGED` | `INSTANCE_CONFIG`: fix the bucket, store folder, permissions or keyring, or use a store with conditional writes. `INSTANCE_KEY_MISSING`: add the named key; keep the instance. `MIGRATION_UNSUPPORTED`: upgrade QEMU to 11.0 or later. `IMAGE_DAMAGED`: download or rebuild the images. |
| `FIX_INPUT` (`InvalidInputError`) | `INSTANCE_INVALID_ID` | Fix the id ([Instance ids](#instance-ids)). |

### Error codes

| Code | Meaning |
|------|---------|
| **`TransientError` (`RETRY`)** | |
| `VM_BOOT_TIMEOUT` | The VM did not boot in time. |
| `QEMU_CRASHED` | QEMU exited or did not come up. |
| `OVERLAY_FAILED` | qemu-img or qemu-storage-daemon could not make a disk image. |
| `GVPROXY_FAILED` | gvproxy did not start or become ready. |
| `CAPACITY` | No resources became free within the admission timeout. |
| `GUEST_UNAVAILABLE` | The guest could not take the call or start the code. The code did not run. |
| `GUEST_SILENT_AFTER_RESTORE` | The guest did not answer after a restore, or could not reseed its random source. |
| `LOCAL_DISK` | A local file of exec-sandbox is missing, or the host cannot read or write a local file now (disk full, quota, I/O error, file handle or memory limit), or has no room for a home disk. |
| `PACKAGE_DOWNLOAD` | A package download failed. |
| `MIGRATION_FAILED` | QEMU did not save or load the VM state. |
| `ASSET_DOWNLOAD` | A VM image download failed. |
| `INSTANCE_STORE_UNAVAILABLE` | The instance store failed, answered badly, or kept changing. |
| **`OutcomeUnknownError` (`VERIFY`)** | |
| `GUEST_OUTCOME_UNKNOWN` | The transport was lost after the call reached the guest. The code may have run. |
| `INSTANCE_CONFLICT` | Another save was stored first, or the id of a first save is taken. This save was not stored; the session stays open. |
| `INSTANCE_SAVE_OUTCOME_UNKNOWN` | The store did not confirm the save. |
| **`SessionClosedError` (`RESTART`)** | |
| `SESSION_CLOSED` | The session is closed. |
| **`InvalidInputError` (`FIX_INPUT`)** | |
| `CODE_INVALID` | The code is empty, only white space, or holds null bytes or a surrogate (U+D800 to U+DFFF). |
| `CODE_TOO_LARGE` | The code is valid text above 1 MiB in UTF-8 bytes, also when it is only white space or holds null bytes. |
| `ENV_VAR_INVALID` | An env var name or value breaks a rule. |
| `OUTPUT_LIMIT` | stdout or stderr went above the guest limit. |
| `PATH_INVALID` | A guest path breaks a rule (empty, too long, outside the sandbox, a folder). |
| `GUEST_IO` | The guest could not read, list or write the path (not found, no access, disk full). |
| `ARGUMENT_INVALID` | An argument breaks a documented limit, such as a timeout range, a local path or a package without a version. |
| `PACKAGE_NOT_ALLOWED` | A package is not in the allow-list. |
| `PACKAGE_INSTALL_FAILED` | The package manager refused the packages. |
| `INSTANCE_INVALID_ID` | The instance id breaks its rule. |
| `SCHEDULER_STATE` | The `Scheduler` is not started, already started, or stopping. |
| **`ConfigError` (`FIX_CONFIG`)** | |
| `HOST_DEPENDENCY` | A binary, system user, cgroup or ACL support is missing, too old or not usable by your user, or the host CPU cannot run the guest CPU. |
| `EXTRA_MISSING` | A Python extra is not installed. |
| `SETTING_INVALID` | A worker setting is not valid. |
| `ASSET_NOT_FOUND` | A VM image is not on this host and was not downloaded. |
| `IMAGE_DAMAGED` | A local guest image does not match its digest: download or rebuild the images. |
| `PLATFORM_UNSUPPORTED` | The OS is not Linux or macOS. |
| `MIGRATION_UNSUPPORTED` | This worker's QEMU cannot save or load VM state (for example below QEMU 11.0). |
| `INSTANCE_CONFIG` | The instance settings are wrong (store, keyring, store check). |
| `INSTANCE_KEY_MISSING` | The instance's key is not in this keyring. The data is intact: do not delete the instance. |
| **`RouteError` (`ROUTE`)** | |
| `INSTANCE_HOST_MISMATCH` | This worker cannot load the saved instance: a value in `required` differs, or another release wrote it (empty `required`, [Upgrades](#upgrades)). |
| `CAPACITY_NEVER_FITS` | The VM is larger than this worker's whole budget. |
| `MIGRATION_REJECTED` | QEMU refused the saved state (only as the cause of another error). |
| **`InstanceGoneError` (`RECREATE`)** | |
| `INSTANCE_NOT_FOUND` | No instance with this id (deleted, expired, or never saved). |
| `INSTANCE_EXPIRED` | Part of the saved state is gone from the store. |
| `INSTANCE_INTEGRITY` | Stored data failed its checks. |
| **`InternalError` (`REPORT`)** | |
| `CLEANUP_UNCONFIRMED` | The cleanup of a VM was not confirmed. |
| `GUEST_PROTOCOL` | The guest sent a bad answer. |
| `INTERNAL` | A bug. |

## Limits

Sizes of code, env var names and values, and paths count UTF-8 bytes.

| Resource | Limit |
|----------|-------|
| Code size | 1 MiB |
| stdout / stderr | 1 MB / 100 KB |
| Packages | 50 (214 bytes each) |
| Env vars | 100 (name: 256 bytes, value: 4096 bytes; no control characters except tab). Names that change how programs load or start, such as `PATH`, `LD_PRELOAD` or `PYTHONPATH`, raise `ENV_VAR_INVALID` |
| Exposed ports | 10 |
| File I/O | 500 MiB per file; path 4096 bytes (255 per component) |
| Timeouts | Execution 1-300 s; package install 300 s per try |
| VM memory | 128 MB minimum (no upper bound) |
| Processes and threads of your code (user 1000) | 1024 (`RLIMIT_NPROC`) |
| Concurrent VMs | Set by admission (host memory, CPU and disk: [SchedulerConfig](#schedulerconfig)). A wait of 120 s fails with `TransientError` (`CAPACITY`); a home disk that cannot fit fails at once with `TransientError` (`LOCAL_DISK`) |
| One saved-state object in S3 | About 78 GiB |

## Key terms

| Term | Meaning |
|------|---------|
| Admission | The check that starts a VM when the host has the memory, CPU and disk for it; until then, the request waits ([Limits](#limits)) |
| Guest, host | The VM, and the machine or container that runs it |
| Guest images | The disk images of one VM: the base image and, with packages, the packages image (`packages_image`) |
| L1, L2, L3 | The snapshot cache: memory snapshots, disk snapshots with the packages, and L2 in S3 ([Snapshot cache](#snapshot-cache)). It holds no saved instance |
| REPL | The interpreter in the VM that runs your code |
| VM images | The kernel, the initramfs and the base disk image of each language ([VM images and offline use](#vm-images-and-offline-use)) |

## Contributing

To contribute, [open an issue](https://github.com/dualeai/exec-sandbox/issues) first to discuss the change. Clone the [repository](https://github.com/dualeai/exec-sandbox), then:

```bash
make install      # Set up the environment
make test         # Run tests
make lint         # Format and lint
make test-sudo    # Tests that need sudo (Linux: qemu-vm user, cgroups); make test does not run them
```

## License

[Apache-2.0](https://opensource.org/licenses/Apache-2.0)
