# Security scope

This tool does not establish publisher trust, audit behavioral safety, or authenticate evaluation receipts. Source verification and model evaluation are separate steps. Treat third-party weights and all merged results as untrusted and keep them away from production until independently evaluated.

Use authentic expected checksums, a private working directory, current dependencies, and a resource-limited evaluation environment. The tool parses local SafeTensors data, not executable model code, but format and dependency bugs are still possible.

Please report suspected vulnerabilities through the repository's private security reporting channel when available. Do not include real model weights, secrets, or private data in public issue reports.
