import xml.etree.ElementTree as ET
import argparse

def merge_xml_files(xml_files, output_file):
    # Initialize counters
    total_tests = 0
    total_failures = 0
    total_disabled = 0
    total_errors = 0
    total_time = 0.0

    # Create the root element for the merged XML
    merged_root = ET.Element("testsuites")
    merged_root.set("name", "AllTests")

    # Process each XML file
    for xml_file in xml_files:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        # Accumulate statistics from the root attributes
        total_tests += int(root.get("tests", "0"))
        total_failures += int(root.get("failures", "0"))
        total_disabled += int(root.get("disabled", "0"))
        total_errors += int(root.get("errors", "0"))
        total_time += float(root.get("time", "0"))

        # Append each <testsuite> element from this file into the merged root
        for testsuite in root.findall("testsuite"):
            merged_root.append(testsuite)

    # Set the accumulated attributes on the merged root element
    merged_root.set("tests", str(total_tests))
    merged_root.set("failures", str(total_failures))
    merged_root.set("disabled", str(total_disabled))
    merged_root.set("errors", str(total_errors))
    merged_root.set("time", f"{total_time:.3f}")

    # Write out the merged XML with the XML declaration
    merged_tree = ET.ElementTree(merged_root)
    merged_tree.write(output_file, encoding="UTF-8", xml_declaration=True)

def main():
    parser = argparse.ArgumentParser(description="Merge XML test reports into a single XML file.")
    parser.add_argument("xml_files", nargs="+", help="List of XML files to merge")
    parser.add_argument("-o", "--output", required=True, help="Output merged XML file")
    args = parser.parse_args()

    merge_xml_files(args.xml_files, args.output)
    print(f"Merged XML written to {args.output}")

if __name__ == "__main__":
    main()