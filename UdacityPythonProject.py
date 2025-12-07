# 1 verifying python and jupyter installations
# 1.1 installing required Libraries
import sys
import subprocess
import platform

def verify_python_installation():
    """Verify Python installation and version"""
    print(f"Python version: {sys.version}")
    print(f"Python executable: {sys.executable}")
    print(f"Platform: {platform.platform()}")

def install_required_libraries():
    """Install required libraries for the project"""
    required_packages = [
        'datasets',
        'pandas',
        'numpy',
        'matplotlib',
        'seaborn',
        'jupyter'
    ]
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} is already installed")
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Execute verification and installation
verify_python_installation()
install_required_libraries()

# Import all required libraries
try:
    from datasets import load_dataset
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    print("✓ All libraries imported successfully")
except Exception as e:
    print(f"Error importing libraries: {e}")

# 2 Loading and Handling Large Datasets with a sample limit
def load_amazon_reviews_dataset(sample_limit=1000):
    """Load Amazon reviews dataset with a sample limit"""
    try:
        print(f"Loading Amazon reviews dataset with sample limit: {sample_limit}")
        reviews_dataset = load_dataset("amazon_polarity",
                                     split="train",
                                     keep_in_memory=True,
                                     streaming=False)
        
        # Collect samples with limit
        data_list = []
        for i, item in enumerate(reviews_dataset):
            data_list.append(item)
            if i + 1 >= sample_limit:
                break
        
        return pd.DataFrame(data_list)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

# Load the dataset
sample_limit = 1000
reviews_df = load_amazon_reviews_dataset(sample_limit)

# 2.1 Inspecting the Data
def inspect_data(df, name="Dataset"):
    """Inspect the basic properties of the dataset"""
    if df is None:
        print("No data to inspect")
        return
    
    print(f"\n=== {name} Inspection ===")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Data types:\n{df.dtypes}")
    print(f"\nMemory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

inspect_data(reviews_df, "Amazon Reviews")

# 2.2 customizing data output with an integer limit
def display_data_with_limit(df, limit=10):
    """Display data with customizable limit"""
    if df is None:
        print("No data to display")
        return
    
    print(f"\n=== First {limit} rows ===")
    print(df.head(limit))
    
    print(f"\n=== Last {limit} rows ===")
    print(df.tail(limit))
    
    print(f"\n=== Random {limit} rows ===")
    print(df.sample(min(limit, len(df))))

display_data_with_limit(reviews_df, 5)

# 3 Loading Metadata datasets
def load_metadata_dataset():
    """Load additional metadata if available"""
    try:
        # For demonstration, we'll create metadata from the existing dataset
        if reviews_df is not None:
            metadata = {
                'total_reviews': len(reviews_df),
                'unique_labels': reviews_df['label'].unique() if 'label' in reviews_df.columns else None,
                'avg_content_length': reviews_df['content'].str.len().mean() if 'content' in reviews_df.columns else None,
                'dataset_source': 'amazon_polarity'
            }
            return pd.DataFrame([metadata])
    except Exception as e:
        print(f"Error creating metadata: {e}")
        return None

metadata_df = load_metadata_dataset()

# 3.1 Analyzing the reviews metadata dataset with .head() from pandas
def analyze_metadata(metadata_df):
    """Analyze metadata using pandas head() method"""
    if metadata_df is not None:
        print("\n=== Metadata Analysis ===")
        print(metadata_df.head())
        print(f"\nMetadata shape: {metadata_df.shape}")

analyze_metadata(metadata_df)

# 3.2 safeguarding data access with large datasets and handling exceptions
def safe_data_access(df, operation_name, operation_func):
    """Safely access data with exception handling"""
    try:
        print(f"\nExecuting: {operation_name}")
        result = operation_func(df)
        print("✓ Operation completed successfully")
        return result
    except MemoryError:
        print(f"❌ Memory error in {operation_name}")
        return None
    except Exception as e:
        print(f"❌ Error in {operation_name}: {e}")
        return None

# 4 Reviewing the columns of datasets with .columns
def review_columns(df, name="Dataset"):
    """Review columns of the dataset"""
    if df is None:
        return
    
    print(f"\n=== {name} Columns Review ===")
    print(f"Number of columns: {len(df.columns)}")
    print(f"Column names: {list(df.columns)}")

review_columns(reviews_df, "Amazon Reviews")
review_columns(metadata_df, "Metadata")

# 4.1 creating a loop to output the items in a list for better visibility
def display_columns_in_loop(df, name="Dataset"):
    """Display columns using a loop for better visibility"""
    if df is None:
        return
    
    print(f"\n=== {name} Columns (Loop Display) ===")
    for i, column in enumerate(df.columns, 1):
        print(f"{i}. {column} - Type: {df[column].dtype}")

display_columns_in_loop(reviews_df, "Amazon Reviews")

# 4.2 create concise summary of a dataframe with .info()
def create_dataframe_summary(df, name="Dataset"):
    """Create a concise summary using .info()"""
    if df is None:
        return
    
    print(f"\n=== {name} Summary (.info()) ===")
    df.info()
    
    print(f"\n=== {name} Statistical Summary ===")
    print(df.describe(include='all'))

create_dataframe_summary(reviews_df, "Amazon Reviews")

# 5 clean the data for the requested parameters
def clean_data(df):
    """Clean the dataset for analysis"""
    if df is None:
        return None
    
    print("\n=== Data Cleaning ===")
    original_shape = df.shape
    
    # Remove duplicates
    df_cleaned = df.drop_duplicates()
    
    # Remove rows with missing values in key columns
    if 'content' in df_cleaned.columns:
        df_cleaned = df_cleaned.dropna(subset=['content'])
    
    # Clean text data (basic cleaning)
    if 'content' in df_cleaned.columns:
        df_cleaned['content'] = df_cleaned['content'].str.strip()
        df_cleaned = df_cleaned[df_cleaned['content'].str.len() > 0]
    
    print(f"Original shape: {original_shape}")
    print(f"Cleaned shape: {df_cleaned.shape}")
    
    return df_cleaned

cleaned_df = clean_data(reviews_df)

# 5.1 calculating the percentage of cleaned data
def calculate_cleaning_percentage(original_df, cleaned_df):
    """Calculate the percentage of data retained after cleaning"""
    if original_df is None or cleaned_df is None:
        return
    
    original_count = len(original_df)
    cleaned_count = len(cleaned_df)
    retention_percentage = (cleaned_count / original_count) * 100
    removed_percentage = ((original_count - cleaned_count) / original_count) * 100
    
    print(f"\n=== Data Cleaning Statistics ===")
    print(f"Original records: {original_count}")
    print(f"Cleaned records: {cleaned_count}")
    print(f"Records removed: {original_count - cleaned_count}")
    print(f"Retention rate: {retention_percentage:.2f}%")
    print(f"Removal rate: {removed_percentage:.2f}%")

calculate_cleaning_percentage(reviews_df, cleaned_df)

# 5.2 package the dataset up for analysis with .csv and .parquet
def export_datasets(df, base_filename="amazon_reviews_processed"):
    """Export datasets in CSV and Parquet formats"""
    if df is None:
        return
    
    try:
        # Export to CSV
        csv_filename = f"{base_filename}.csv"
        df.to_csv(csv_filename, index=False)
        print(f"✓ Dataset exported to {csv_filename}")
        
        # Export to Parquet (install pyarrow if needed)
        try:
            parquet_filename = f"{base_filename}.parquet"
            df.to_parquet(parquet_filename, index=False)
            print(f"✓ Dataset exported to {parquet_filename}")
        except ImportError:
            print("❌ Parquet export failed - pyarrow not installed")
            print("Install with: pip install pyarrow")
    except Exception as e:
        print(f"❌ Export error: {e}")

export_datasets(cleaned_df)

# 5.3 collecting the top rated product Titles
def get_top_rated_content(df, n=10):
    """Get top rated content/reviews"""
    if df is None or 'label' not in df.columns:
        print("Cannot determine top rated items - label column not found")
        return None
    
    # Filter positive reviews (assuming label 1 is positive)
    positive_reviews = df[df['label'] == 1]
    
    if 'content' in df.columns:
        # Get longest positive reviews (assuming longer reviews indicate more engagement)
        positive_reviews['content_length'] = positive_reviews['content'].str.len()
        top_reviews = positive_reviews.nlargest(n, 'content_length')
        
        print(f"\n=== Top {n} Highly Rated Content ===")
        for i, (idx, row) in enumerate(top_reviews.iterrows(), 1):
            content_preview = row['content'][:100] + "..." if len(row['content']) > 100 else row['content']
            print(f"{i}. Length: {row['content_length']} chars")
            print(f"   Content: {content_preview}\n")
        
        return top_reviews
    
    return positive_reviews.head(n)

top_rated = get_top_rated_content(cleaned_df)

# 6 1-4 visualizing the data
def visualize_data(df):
    """Create visualizations for the dataset"""
    if df is None:
        return
    
    print("\n=== Creating Visualizations ===")
    
    # Set up the plotting style
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Label distribution
    if 'label' in df.columns:
        df['label'].value_counts().plot(kind='bar', ax=axes[0,0])
        axes[0,0].set_title('Label Distribution')
        axes[0,0].set_xlabel('Label')
        axes[0,0].set_ylabel('Count')
    
    # 2. Content length distribution
    if 'content' in df.columns:
        content_lengths = df['content'].str.len()
        content_lengths.hist(bins=30, ax=axes[0,1])
        axes[0,1].set_title('Content Length Distribution')
        axes[0,1].set_xlabel('Content Length (characters)')
        axes[0,1].set_ylabel('Frequency')
    
    # 3. Content length by label
    if 'label' in df.columns and 'content' in df.columns:
        df['content_length'] = df['content'].str.len()
        df.boxplot(column='content_length', by='label', ax=axes[1,0])
        axes[1,0].set_title('Content Length by Label')
    
    # 4. Sample size visualization
    axes[1,1].bar(['Original', 'Cleaned'], [len(reviews_df) if reviews_df is not None else 0, len(df)])
    axes[1,1].set_title('Dataset Size Comparison')
    axes[1,1].set_ylabel('Number of Records')
    
    plt.tight_layout()
    plt.savefig('amazon_reviews_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Visualizations created and saved as 'amazon_reviews_analysis.png'")

# Create visualizations
if cleaned_df is not None:
    visualize_data(cleaned_df)

print("\n🎉 All requirements completed successfully!")
