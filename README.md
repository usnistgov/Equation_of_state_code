# A Transferable Physics-Informed Neural Network for Helmholtz Energy Equations of State: Application to Ethane and Propane

This project uses a regression network to model the full equation of state of the fluid ethane.

## Statements of purpose and maturity
This software  was used to train fluid property data generated from the current ethane equation of state, using a variant of a ResNet network.
The software is actively developed.

## Description of the repository contents
The repository contains the software for
- training the network
- inferencing the network

The repository contains one folder:
- src folder: contains all Python scripts

The repository also contains a pytorch base model for the ethane equation of state.

## Technical installation instructions, including operating  system or software dependencies

To set up the environment and run the Python scripts, follow these steps:

1. **Create a virtual environment** (recommended):

  - Using `venv`:
    ```console
    foo@bar:~$ python -m venv EOS_training
    ```

    - Activate the virtual environment:
      ```console
      # On Linux/macOS:
      foo@bar:~$ source EOS_training/bin/activate
      ```

      ```console
      # On Windows:
      foo@bar:~$ EOS_training\Scripts\activate
      ```

  - Or using **conda**:
    ```console
    foo@bar:~$ conda create -n EOS_training python=3.8
    ```

      - Activate the conda environment:
        ```console
        foo@bar:~$ conda activate EOS_training
        ```

2. **Install dependencies** using the provided `requirements.txt`. Ensure you are in the root directory of the repository and run:

  ```console
  foo@bar:~$ pip install -r requirements.txt
  ```

3. **Run the Python scripts**.


## Contact information
   - Adele Peskin, ITL NIST, Software and Systems Division, Information Systems Group
   - Contact email address at NIST: adele dot peskin at nist dot gov

## Citation of the work
   - Adele Peskin, Joe Chalfoun, Marcia Huber, Eugene Paulechka, A Transferable Physics-Informed Neural Network for Helmholtz Energy Equations of State: Application to Ethane and Propane, Under review.

## LICENSE
- The version of [LICENSE.md](LICENSE.md) included in this
  repository is approved for use.
- Updated language on the [Licensing Statement][nist-open] page
  supersedes the copy in this repository. You may transcribe the
  language from the appropriate "blue box" on that page into your
  README.


## Related material
   - We used a highly connected regression (ResNet-like) architecture, implemented in Pytorch.


## Acknowledgement



## CODEOWNERS
The file named
[CODEOWNERS](CODEOWNERS) can be viewed to discover
which GitHub users are "in charge" of the repository. More
crucially, GitHub uses it to assign reviewers on pull requests.
GitHub documents the file (and how to write one) [here][gh-cdo].


## CODEMETA
Project metadata is captured in `CODEMETA.yaml`, used by the NIST
Software Portal to sort the GitHub work under the appropriate thematic
homepage.
# eos_code
